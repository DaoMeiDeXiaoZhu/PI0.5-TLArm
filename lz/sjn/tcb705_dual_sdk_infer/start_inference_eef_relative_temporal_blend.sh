#!/usr/bin/env bash
# Frame-chain-relative Pi0.5 baseline, RTC frontend in temporal_blend mode.
#
# This checkpoint (pi05_tcb705_normal_kuzuo_relative_0912) was trained with a
# per-step SE(3) delta chain -- action[i] = inv(T(state_i)) @ T(state_{i+1})
# for each arm, exactly the main pika/umi project's get_action_8d convention
# (see start_inference_eef_relative_no_rtc.sh's header for the full writeup
# and the empirical check that ruled out the chunk-start-anchored reading
# an earlier version of this comment assumed).
#
# temporal_blend is used here out of caution, not because official
# model-space RTC (--stream-policy-mode=rtc) is known to need it: umi-RTC/umi
# /训练，推理脚本/policy_server.py runs official RTC guidance on exactly this
# kind of per-step delta chain with zero reanchoring ("leftover直接用模型raw
# 输出, 基准对齐由「RTC跳过delay步」隐式完成"), because a leftover chunk's raw
# output already represents the same kind of quantity a freshly-generated
# chunk's early steps do. rtc_policy_server.py still hard-refuses
# --relative-actions with --stream-policy-mode=rtc for now; revisit that once
# this script's non-guided path is validated on real hardware.
#
# What this script actually does: every chunk is generated independently (no
# cross-chunk model-space guidance), then reconstructed to absolute using
# only its own chunk-start state before the pose-space overlap blend:
#   chunk generated -> policy_postprocessor (denormalize) -> reconstruct
#   this chunk to absolute by composing its steps in order (T_0 = T(state),
#   T_{i+1} = T_i @ T_delta(action[i])) -> pose-space overlap blend against
#   the (already-absolute) previous chunk's tail -> shared queue -> EEF step
#   limits -> CuRobo IK -> LocalMotion -> 100 Hz SDK servoJ.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RTC=true
export RELATIVE_ACTIONS=true
export STREAM_POLICY_MODE=temporal_blend
export IMAGE_RESIZE_MODE="${IMAGE_RESIZE_MODE:-pi05_pad}"

# How many trailing steps of the previous (already-absolute) chunk to blend
# against the head of the new one, in pose space. Independent of RTC's own
# execution_horizon (that parameter only matters for --stream-policy-mode=rtc).
export STREAM_TEMPORAL_BLEND_STEPS="${STREAM_TEMPORAL_BLEND_STEPS:-12}"

export CONTROL_HZ="${CONTROL_HZ:-100}"
export EEF_EXECUTION_BATCH="${EEF_EXECUTION_BATCH:-5}"

export LOCAL_MOTION_LOWPASS_ALPHA="${LOCAL_MOTION_LOWPASS_ALPHA:-0.90}"
export LOCAL_MOTION_SPLINE_HORIZON_SAMPLES="${LOCAL_MOTION_SPLINE_HORIZON_SAMPLES:-1.5}"

export INITIALIZE_GRIPPERS_BEFORE_INFERENCE="${INITIALIZE_GRIPPERS_BEFORE_INFERENCE:-false}"
export PRESERVE_GRIPPERS_ON_START="${PRESERVE_GRIPPERS_ON_START:-true}"
export REQUIRE_GRIPPERS_OPEN_ON_START="${REQUIRE_GRIPPERS_OPEN_ON_START:-true}"
export SHOW_CAMERAS="${SHOW_CAMERAS:-false}"

export CHECKPOINT="${CHECKPOINT:-/home/ubuntu/lz/tcb_pi05_pipeline/outputs/lerobot/pi05_tcb705_normal_kuzuo_relative_0912_030000/pretrained_model}"
# Same role as in start_inference_eef_relative_no_rtc.sh: only used to validate
# camera keys and 16-D state/action feature names against the checkpoint. The
# checkpoint's own bundled normalizer stats are what actually get used.
export DATASET_ROOT="${DATASET_ROOT:-/home/ubuntu/lz/tcb_pi05_pipeline/data/raw/new_data/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"
export DATASET_REPO_ID="${DATASET_REPO_ID:-local/lerobot_v3_eef_quaternion_v2_mix_2890_pi05_224_global_crop_0_140_640_340}"

# Small default: this launcher, the reconstruction-inside-RTC wiring, and
# this checkpoint (still training, evaluated offline only) are all
# unverified together on real hardware. Override STEPS explicitly once a
# short run looks sane.
export STEPS="${STEPS:-200}"

exec "${BASE_DIR}/start_inference_eef_curobo.sh" "$@"
