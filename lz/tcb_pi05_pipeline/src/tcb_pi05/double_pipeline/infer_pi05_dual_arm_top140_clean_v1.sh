#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${BASE_DIR}/../../.." && pwd)"

ROS_DISTRO="${ROS_DISTRO:-jazzy}"
if [[ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]]; then
  # shellcheck disable=SC1090
  set +u
  source "/opt/ros/${ROS_DISTRO}/setup.bash"
  set -u
fi
if [[ -f "/home/ubuntu/lz/gripper/gripper_single/install/setup.bash" ]]; then
  # shellcheck disable=SC1091
  set +u
  source "/home/ubuntu/lz/gripper/gripper_single/install/setup.bash"
  set -u
fi
if [[ -f "/home/ubuntu/lz/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands/install/setup.bash" ]]; then
  # shellcheck disable=SC1091
  set +u
  source "/home/ubuntu/lz/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands/install/setup.bash"
  set -u
fi

export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros-log}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-3}"

PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python}"
CHECKPOINT="${CHECKPOINT:-$ROOT_DIR/outputs/lerobot/pi05_tcb705_dual_fold_shorts_clean_v1_relative_corrected_20k_20260719_130730/checkpoints/020000/pretrained_model}"
DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/data/lerobot_v3/dual_arm_fold_shorts_joint_target_state16_top140_clean_v1}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/tcb705_dual_fold_shorts_joint_target_state16_top140_clean_v1}"
URDF_PATH="${URDF_PATH:-/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf}"
SDK_LIMIT_SOURCE="${SDK_LIMIT_SOURCE:-/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/tl_kinematics/tl_vr_direct_sdk_teleop_dual.py}"
TASK="${TASK:-Fold the shorts}"
STEPS="${STEPS:-100}"
CONTROL_HZ="${CONTROL_HZ:-5}"
REPLAN_STEPS="${REPLAN_STEPS:-1}"
MAX_JOINT_STEP_DEG="${MAX_JOINT_STEP_DEG:-1}"
MAX_TCP_STEP_M="${MAX_TCP_STEP_M:-0.01}"
WARMUP_INFERENCES="${WARMUP_INFERENCES:-1}"
MIN_TCP_Z="${MIN_TCP_Z:-0.1654972777}"
LEFT_MIN_TCP_X="${LEFT_MIN_TCP_X:-0.16}"
RIGHT_MIN_TCP_X="${RIGHT_MIN_TCP_X:-0.16}"
GLOBAL_CROP="${GLOBAL_CROP:-0,140,640,340}"
DRY_RUN="${DRY_RUN:-true}"
APPLY_GRIPPER="${APPLY_GRIPPER:-false}"
OFFLINE_GATE_PASSED="${OFFLINE_GATE_PASSED:-false}"
OUTPUT_BACKEND="${OUTPUT_BACKEND:-direct_sdk_replay}"
JOINT_STATE_TOPIC="${JOINT_STATE_TOPIC:-/tlibot_vr_direct_sdk/current_joint_states}"
LEFT_TARGET_TOPIC="${LEFT_TARGET_TOPIC:-/left/rollout/joint_position_absolute_raw}"
RIGHT_TARGET_TOPIC="${RIGHT_TARGET_TOPIC:-/right/rollout/joint_position_absolute_raw}"
DEBUG_DIR="${DEBUG_DIR:-$BASE_DIR/rollout_reports/$(date +%Y%m%d_%H%M%S)_clean_v1_$$}"
ANALYZER_PYTHON="${ANALYZER_PYTHON:-/usr/bin/python3}"

if [[ "$DRY_RUN" != "true" && "$DRY_RUN" != "1" && "$OFFLINE_GATE_PASSED" != "true" ]]; then
  echo "Live rollout blocked: OFFLINE_GATE_PASSED is not true." >&2
  echo "The selected checkpoint has not passed the full joint-limit/chunk gate." >&2
  exit 2
fi
if [[ "$REPLAN_STEPS" != "1" ]]; then
  echo "clean-v1 safety gate requires REPLAN_STEPS=1; got $REPLAN_STEPS" >&2
  exit 2
fi

args=(
  "$BASE_DIR/rollout_pi05_joint_target_dual_arm.py"
  --checkpoint "$CHECKPOINT"
  --dataset-root "$DATASET_ROOT"
  --repo-id "$DATASET_REPO_ID"
  --task "$TASK"
  --steps "$STEPS"
  --control-hz "$CONTROL_HZ"
  --replan-steps "$REPLAN_STEPS"
  --output-backend "$OUTPUT_BACKEND"
  --joint-state-topic "$JOINT_STATE_TOPIC"
  --left-target-topic "$LEFT_TARGET_TOPIC"
  --right-target-topic "$RIGHT_TARGET_TOPIC"
  --debug-dir "$DEBUG_DIR"
  --global-crop "$GLOBAL_CROP"
  --max-joint-step-deg "$MAX_JOINT_STEP_DEG"
  --limit-joint-step
  --max-tcp-step-m "$MAX_TCP_STEP_M"
  --warmup-inferences "$WARMUP_INFERENCES"
  --min-tcp-z "$MIN_TCP_Z"
  --left-min-tcp-x "$LEFT_MIN_TCP_X"
  --right-min-tcp-x "$RIGHT_MIN_TCP_X"
  --workspace-limit-stop-count 1
  --urdf-path "$URDF_PATH"
  --sdk-limit-source "$SDK_LIMIT_SOURCE"
  --enforce-joint-limits
  --stop-on-joint-limit
  --stop-on-workspace-limit
  --confirm-first-action
)
if [[ "$DRY_RUN" == "true" || "$DRY_RUN" == "1" ]]; then
  args+=(--dry-run)
fi
if [[ "$APPLY_GRIPPER" == "true" || "$APPLY_GRIPPER" == "1" ]]; then
  args+=(--apply-gripper)
fi

echo "PI0.5 clean-v1 guarded rollout"
echo "checkpoint          = $CHECKPOINT"
echo "steps/hz/replan     = $STEPS / $CONTROL_HZ / $REPLAN_STEPS"
echo "max_joint_step_deg  = $MAX_JOINT_STEP_DEG"
echo "max_tcp_step_m      = $MAX_TCP_STEP_M"
echo "warmup_inferences   = $WARMUP_INFERENCES"
echo "joint_limit_policy  = reject and stop"
echo "dry_run             = $DRY_RUN"
echo "offline_gate_passed = $OFFLINE_GATE_PASSED"
echo "report_dir          = $DEBUG_DIR"

set +e
"$PYTHON_BIN" "${args[@]}"
rollout_status=$?
set -e

analysis_status=0
if [[ "$DRY_RUN" == "true" || "$DRY_RUN" == "1" ]]; then
  if [[ ! -f "$DEBUG_DIR/run_config.json" || ! -f "$DEBUG_DIR/rollout.jsonl" ]]; then
    echo "No complete rollout report was created; automatic analysis skipped." >&2
  else
    set +e
    "$ANALYZER_PYTHON" "$BASE_DIR/analyze_rollout_report.py" "$DEBUG_DIR"
    analysis_status=$?
    set -e
  fi
else
  echo "Live rollout finished; dry-run gate analysis skipped. Raw report: $DEBUG_DIR"
fi

if [[ $rollout_status -ne 0 ]]; then
  exit "$rollout_status"
fi
exit "$analysis_status"
