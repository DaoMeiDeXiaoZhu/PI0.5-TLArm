#!/usr/bin/env bash
# PI0.5 dual-arm Fold-the-shorts live inference for the 16D EEF-quaternion model.
# The direct-SDK node must be launched with DIRECT_ENABLE_REPLAY_INPUTS=1.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${BASE_DIR}/../../.." && pwd)"

ROS_DISTRO="${ROS_DISTRO:-jazzy}"
if [[ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]]; then
  set +u
  source "/opt/ros/${ROS_DISTRO}/setup.bash"
  set -u
fi
if [[ -f "/home/ubuntu/lz/gripper/gripper_single/install/setup.bash" ]]; then
  set +u
  source "/home/ubuntu/lz/gripper/gripper_single/install/setup.bash"
  set -u
fi
if [[ -f "/home/ubuntu/lz/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands/install/setup.bash" ]]; then
  set +u
  source "/home/ubuntu/lz/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands/install/setup.bash"
  set -u
fi

export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros-log}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-3}"

PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python}"
CHECKPOINT="${CHECKPOINT:-/home/ubuntu/lz/721eff/010000/pretrained_model}"
DATASET_ROOT="${DATASET_ROOT:-${ROOT_DIR}/data/lerobot_v3/dual_arm_fold_shorts_eef_quaternion_state16_top140_clean_v1}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/dual_arm_fold_shorts_eef_quaternion_state16_top140_clean_v1}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${ROOT_DIR}/cache/huggingface/paligemma-3b-pt-224}"
TASK="${TASK:-Fold the shorts}"
STEPS="${STEPS:-900}"
CONTROL_HZ="${CONTROL_HZ:-30}"
REPLAN_STEPS="${REPLAN_STEPS:-5}"
GLOBAL_CROP="${GLOBAL_CROP:-0,140,640,340}"
MAX_EEF_POS_STEP_M="${MAX_EEF_POS_STEP_M:-0.03}"
MAX_EEF_ROT_STEP_RAD="${MAX_EEF_ROT_STEP_RAD:-0.35}"
LIMIT_EEF_STEP="${LIMIT_EEF_STEP:-true}"
DRY_RUN="${DRY_RUN:-true}"
APPLY_GRIPPER="${APPLY_GRIPPER:-false}"
CONFIRM_FIRST_ACTION="${CONFIRM_FIRST_ACTION:-true}"
LEFT_TARGET_TOPIC="${LEFT_TARGET_TOPIC:-/left/rollout/eef_pose_absolute_raw}"
RIGHT_TARGET_TOPIC="${RIGHT_TARGET_TOPIC:-/right/rollout/eef_pose_absolute_raw}"

args=(
  "${BASE_DIR}/rollout_pi05_eef_quaternion_dual_arm.py"
  --checkpoint "${CHECKPOINT}"
  --dataset-root "${DATASET_ROOT}"
  --repo-id "${DATASET_REPO_ID}"
  --tokenizer-path "${TOKENIZER_PATH}"
  --task "${TASK}"
  --steps "${STEPS}"
  --control-hz "${CONTROL_HZ}"
  --replan-steps "${REPLAN_STEPS}"
  --global-crop "${GLOBAL_CROP}"
  --max-eef-pos-step-m "${MAX_EEF_POS_STEP_M}"
  --max-eef-rot-step-rad "${MAX_EEF_ROT_STEP_RAD}"
  --left-target-topic "${LEFT_TARGET_TOPIC}"
  --right-target-topic "${RIGHT_TARGET_TOPIC}"
)
if [[ "${LIMIT_EEF_STEP}" == "true" || "${LIMIT_EEF_STEP}" == "1" ]]; then
  args+=(--limit-eef-step)
fi
if [[ "${APPLY_GRIPPER}" == "true" || "${APPLY_GRIPPER}" == "1" ]]; then
  args+=(--apply-gripper)
fi
if [[ "${DRY_RUN}" != "true" && "${DRY_RUN}" != "1" ]]; then
  args+=(--execute)
  if [[ "${CONFIRM_FIRST_ACTION}" == "true" || "${CONFIRM_FIRST_ACTION}" == "1" ]]; then
    args+=(--confirm-first-action)
  fi
fi

echo "PI0.5 dual-arm EEF-quaternion live inference"
echo "checkpoint      = ${CHECKPOINT}"
echo "dataset_root    = ${DATASET_ROOT}"
echo "ROS_DOMAIN_ID   = ${ROS_DOMAIN_ID}"
echo "state/action    = left xyz+wxyz+gripper + right xyz+wxyz+gripper"
echo "direct-sdk out  = ${LEFT_TARGET_TOPIC}, ${RIGHT_TARGET_TOPIC}"
echo "steps/hz/replan = ${STEPS} / ${CONTROL_HZ} / ${REPLAN_STEPS}"
echo "eef limits      = ${MAX_EEF_POS_STEP_M}m / ${MAX_EEF_ROT_STEP_RAD}rad; limit=${LIMIT_EEF_STEP}"
echo "dry_run         = ${DRY_RUN}; apply_gripper=${APPLY_GRIPPER}"
if [[ "${DRY_RUN}" == "true" || "${DRY_RUN}" == "1" ]]; then
  echo "dry-run only: set DRY_RUN=false only after direct-SDK replay inputs are enabled."
fi

exec "${PYTHON_BIN}" "${args[@]}"
