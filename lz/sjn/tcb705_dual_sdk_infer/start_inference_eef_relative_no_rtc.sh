#!/usr/bin/env bash
# Frame-chain-relative Pi0.5 baseline (NO RTC).
#
# This checkpoint (pi05_tcb705_normal_kuzuo_relative_0912) was trained with a
# per-step SE(3) delta chain -- action[i] = inv(T(state_i)) @ T(state_{i+1})
# for each arm, exactly the main pika/umi project's get_action_8d convention
# (mirrored on the conversion side by convert_to_lerobot_v3_eef_quaternion_2
# .py's get_delta_action_16d). state_i is the ACTUAL pose at step i, not one
# fixed reference shared by the whole predicted chunk -- an earlier version
# of this comment (and of common.py's reconstruct_relative_eef_action) got
# that wrong and was corrected after checking against real training data
# (chunk-start-anchored reconstruction: up to ~29cm error; sequential
# composition: ~1e-11m). Gripper dims stay absolute, unchanged.
# The checkpoint's own policy_postprocessor.json does NOT reconstruct
# absolute actions (absolute_actions_processor is disabled), so
# policy_server.py must be told to do it: RELATIVE_ACTIONS=true composes the
# chunk in order (T_0 = T(state), T_{i+1} = T_i @ T_delta(action[i])) before
# anything else in the pipeline (EEF step limits, CuRobo IK, LocalMotion)
# ever sees the action.
#
# RTC is intentionally not offered here for now, but likely doesn't need to
# be blocked on principle: since this is a real per-step chain (not
# chunk-start-anchored), a leftover chunk's raw model-space output represents
# the same kind of quantity a freshly-generated chunk's early steps do --
# umi-RTC/umi/训练，推理脚本/policy_server.py runs official RTC guidance on
# exactly this kind of per-step delta with no reanchoring at all ("leftover
# 直接用模型raw输出, 基准对齐由「RTC跳过delay步」隐式完成"). rtc_policy_server
# .py currently still hard-refuses --relative-actions with
# --stream-policy-mode=rtc out of caution -- reconsider that once this
# non-RTC path is validated on real hardware.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RTC=false
export RELATIVE_ACTIONS=true
export IMAGE_RESIZE_MODE="${IMAGE_RESIZE_MODE:-pi05_pad}"

# Short prefix per chunk, synchronous re-observe/replan -- same rationale as
# start_inference_eef_smooth_no_rtc.sh: this is the model/bottom-control
# baseline, not the low-latency execution path.
export EXECUTION_HORIZON="${EXECUTION_HORIZON:-10}"
export CONTROL_HZ="${CONTROL_HZ:-100}"
export EEF_EXECUTION_BATCH="${EEF_EXECUTION_BATCH:-5}"

export LOCAL_MOTION_LOWPASS_ALPHA="${LOCAL_MOTION_LOWPASS_ALPHA:-0.90}"
export LOCAL_MOTION_SPLINE_HORIZON_SAMPLES="${LOCAL_MOTION_SPLINE_HORIZON_SAMPLES:-1.5}"

export INITIALIZE_GRIPPERS_BEFORE_INFERENCE="${INITIALIZE_GRIPPERS_BEFORE_INFERENCE:-false}"
export PRESERVE_GRIPPERS_ON_START="${PRESERVE_GRIPPERS_ON_START:-true}"
export REQUIRE_GRIPPERS_OPEN_ON_START="${REQUIRE_GRIPPERS_OPEN_ON_START:-true}"
export SHOW_CAMERAS="${SHOW_CAMERAS:-true}"

export CHECKPOINT="${CHECKPOINT:-/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/pi05_tcb705_normal_kuzuo_relative_0912_030000/pretrained_model}"
# This dataset is NOT the model's training data -- it is only used by
# policy_server.py to validate camera keys and the 16-D state/action feature
# names (both datasets share the same eef_quaternion_v2 naming convention).
# The checkpoint's own bundled normalizer stats are what actually get used;
# see policy_preprocessor_step_3_normalizer_processor.safetensors inside
# CHECKPOINT.
export DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/data/raw/new_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-local/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"

# Small default: this launcher, the reconstruction math, and this checkpoint
# (still training, evaluated offline only) are all unverified together on
# real hardware. Override STEPS explicitly once a short run looks sane.
export STEPS="${STEPS:-200}"

exec "${BASE_DIR}/start_inference_eef_curobo.sh" "$@"
