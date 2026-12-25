#!/usr/bin/env bash
# Frame-chain-relative Pi0.5 inference WITH official RTC guidance.
#
# Same delta convention as start_inference_eef_relative_no_rtc.sh: action[i] is
# a per-step SE(3) delta between consecutive frames (gripper dims stay
# absolute); RELATIVE_ACTIONS=true reconstructs it into an absolute EEF target
# right after this chunk's own postprocessor runs.
#
# Unlike the no-RTC script, this now allows --stream-policy-mode=rtc. That was
# hard-refused earlier out of caution; after reading LeRobot's own RTC
# guidance (denoise_step in modeling_rtc.py) and this project's own RTC queue,
# the block turned out to be unnecessary:
#   - guidance compares prev_chunk_left_over[k] to the new chunk's own step k
#     elementwise, both raw per-step deltas for the same real time index once
#     inference_delay lines them up -- well-defined for this delta convention,
#     no reconstruction needed first;
#   - rtc_policy_server.py's SharedActionQueue already keeps guidance's input
#     (`original`, raw model output) and the executed copy (`processed`,
#     where reconstruction runs) in separate buffers, so reconstruction can
#     never leak into what guidance reads.
# This combination has NOT been run on real hardware yet -- STEPS defaults
# small below for that reason, same as the no-RTC script's first runs.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RTC=true
export RTC_OFFICIAL_SEMANTICS=true
export RTC_PROCESS_FRONTEND=true
export RELATIVE_ACTIONS=true
export RTC_FPS="${RTC_FPS:-30.0}"
export RTC_EXECUTION_HORIZON="${RTC_EXECUTION_HORIZON:-30}"
export RTC_MAX_GUIDANCE_WEIGHT="${RTC_MAX_GUIDANCE_WEIGHT:-10.0}"
export RTC_QUEUE_THRESHOLD="${RTC_QUEUE_THRESHOLD:-30}"
export RTC_NUM_INFERENCE_STEPS="${RTC_NUM_INFERENCE_STEPS:-10}"
export RTC_ATTENTION_SCHEDULE="${RTC_ATTENTION_SCHEDULE:-ONES}"
export RTC_EXECUTABLE_BLEND_STEPS=0
export STREAM_POLICY_MODE=rtc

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

export SHOW_CAMERAS="${SHOW_CAMERAS:-true}"
export RTC_STATE_FEEDBACK_HZ="${RTC_STATE_FEEDBACK_HZ:-10.0}"

export LOCAL_MOTION_LOWPASS_ALPHA="${LOCAL_MOTION_LOWPASS_ALPHA:-0.90}"
export LOCAL_MOTION_SPLINE_HORIZON_SAMPLES="${LOCAL_MOTION_SPLINE_HORIZON_SAMPLES:-1.5}"

export INITIALIZE_GRIPPERS_BEFORE_INFERENCE="${INITIALIZE_GRIPPERS_BEFORE_INFERENCE:-false}"
export PRESERVE_GRIPPERS_ON_START="${PRESERVE_GRIPPERS_ON_START:-true}"
export REQUIRE_GRIPPERS_OPEN_ON_START="${REQUIRE_GRIPPERS_OPEN_ON_START:-true}"
export GRIPPER_OPEN_MIN_NORMALIZED="${GRIPPER_OPEN_MIN_NORMALIZED:-0.90}"

export CHECKPOINT="${CHECKPOINT:-/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/pi05_tcb705_normal_kuzuo_relative_0912_040000/pretrained_model}"
# Metadata/schema check only (camera keys + 16-D state/action feature names) --
# not this model's own training data. See start_inference_eef_relative_no_rtc.sh.
export DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/data/raw/new_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-local/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"

# Small default: this is RTC's first-ever run with a relative-action
# checkpoint. Override STEPS explicitly once a short run looks sane.
export STEPS="${STEPS:-200}"

exec "${BASE_DIR}/start_inference_eef_curobo.sh" "$@"
