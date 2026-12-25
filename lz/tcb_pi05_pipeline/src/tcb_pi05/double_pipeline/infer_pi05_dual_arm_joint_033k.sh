#!/usr/bin/env bash
# PI0.5 dual-arm absolute-joint-target inference for 721joint/033000.
#
# Default is dry-run.  For live motion, start the direct-SDK replay-input
# bridge first, complete offline validation, then explicitly set both
# DRY_RUN=false and OFFLINE_GATE_PASSED=true.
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
CHECKPOINT="${CHECKPOINT:-/home/ubuntu/lz/721joint/033000/pretrained_model}"
DATASET_ROOT="${DATASET_ROOT:-${ROOT_DIR}/data/lerobot_v3/dual_arm_fold_shorts_joint_target_state16_top140_clean_v1}"
DATASET_REPO_ID="${DATASET_REPO_ID:-local/tcb705_dual_fold_shorts_joint_target_state16_top140_clean_v1}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${ROOT_DIR}/cache/huggingface/paligemma-3b-pt-224}"
TASK="${TASK:-Fold the shorts}"
SUBTASK="${SUBTASK:-}"
SUBTASK_TOPIC="${SUBTASK_TOPIC:-}"

STEPS="${STEPS:-100}"
CONTROL_HZ="${CONTROL_HZ:-5}"
REPLAN_STEPS="${REPLAN_STEPS:-1}"
WARMUP_INFERENCES="${WARMUP_INFERENCES:-1}"
MAX_JOINT_STEP_DEG="${MAX_JOINT_STEP_DEG:-1}"
MAX_TCP_STEP_M="${MAX_TCP_STEP_M:-0.01}"
MIN_TCP_Z="${MIN_TCP_Z:-0.1654972777}"
LEFT_MIN_TCP_X="${LEFT_MIN_TCP_X:-0.16}"
RIGHT_MIN_TCP_X="${RIGHT_MIN_TCP_X:-0.16}"
GLOBAL_CROP="${GLOBAL_CROP:-0,140,640,340}"

DRY_RUN="${DRY_RUN:-true}"
APPLY_GRIPPER="${APPLY_GRIPPER:-false}"
GRIPPER_COMMAND_MODE="${GRIPPER_COMMAND_MODE:-binary}"
LEFT_GRIPPER_TARGET_TOPIC="${LEFT_GRIPPER_TARGET_TOPIC:-/fd_robot/manipulator/receive_movetgt_left}"
RIGHT_GRIPPER_TARGET_TOPIC="${RIGHT_GRIPPER_TARGET_TOPIC:-/fd_robot/manipulator/receive_movetgt_right}"
GRIPPER_TARGET_CLOSED="${GRIPPER_TARGET_CLOSED:-3}"
GRIPPER_TARGET_OPEN="${GRIPPER_TARGET_OPEN:-1000}"
GRIPPER_OPEN_THRESHOLD="${GRIPPER_OPEN_THRESHOLD:-0.8}"
GRIPPER_CLOSE_THRESHOLD="${GRIPPER_CLOSE_THRESHOLD:-0.8}"
OFFLINE_GATE_PASSED="${OFFLINE_GATE_PASSED:-false}"

OUTPUT_BACKEND="${OUTPUT_BACKEND:-direct_sdk_replay}"
JOINT_STATE_TOPIC="${JOINT_STATE_TOPIC:-/tlibot_vr_direct_sdk/current_joint_states}"
LEFT_TARGET_TOPIC="${LEFT_TARGET_TOPIC:-/left/rollout/joint_position_absolute_raw}"
RIGHT_TARGET_TOPIC="${RIGHT_TARGET_TOPIC:-/right/rollout/joint_position_absolute_raw}"
URDF_PATH="${URDF_PATH:-/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf}"
SDK_LIMIT_SOURCE="${SDK_LIMIT_SOURCE:-/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/tl_kinematics/tl_vr_direct_sdk_teleop_dual.py}"
DEBUG_DIR="${DEBUG_DIR:-${BASE_DIR}/rollout_reports_joint/$(date +%Y%m%d_%H%M%S)_033k_$$}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "PI05 Python not found: $PYTHON_BIN" >&2
  exit 2
fi
if [[ ! -f "$CHECKPOINT/config.json" ]]; then
  echo "Checkpoint config not found: $CHECKPOINT/config.json" >&2
  exit 2
fi
if ! grep -q '"use_relative_actions"[[:space:]]*:[[:space:]]*false' "$CHECKPOINT/config.json"; then
  echo "Refusing to run: checkpoint must use absolute joint targets (use_relative_actions=false)." >&2
  exit 2
fi
if [[ ! -f "$DATASET_ROOT/meta/info.json" ]]; then
  echo "Dataset metadata not found: $DATASET_ROOT/meta/info.json" >&2
  exit 2
fi
if [[ ! -f "$TOKENIZER_PATH/tokenizer_config.json" ]]; then
  echo "Local tokenizer not found: $TOKENIZER_PATH/tokenizer_config.json" >&2
  exit 2
fi
if [[ "$DRY_RUN" != "true" && "$DRY_RUN" != "1" && "$OFFLINE_GATE_PASSED" != "true" ]]; then
  echo "Live rollout blocked: set OFFLINE_GATE_PASSED=true after offline validation." >&2
  exit 2
fi
if [[ "$REPLAN_STEPS" != "1" ]]; then
  echo "Safety setting requires REPLAN_STEPS=1; got $REPLAN_STEPS" >&2
  exit 2
fi

args=(
  "$BASE_DIR/rollout_pi05_joint_target_dual_arm.py"
  --checkpoint "$CHECKPOINT"
  --dataset-root "$DATASET_ROOT"
  --repo-id "$DATASET_REPO_ID"
  --tokenizer-path "$TOKENIZER_PATH"
  --task "$TASK"
  --steps "$STEPS"
  --control-hz "$CONTROL_HZ"
  --replan-steps "$REPLAN_STEPS"
  --output-backend "$OUTPUT_BACKEND"
  --joint-state-topic "$JOINT_STATE_TOPIC"
  --left-target-topic "$LEFT_TARGET_TOPIC"
  --right-target-topic "$RIGHT_TARGET_TOPIC"
  --global-crop "$GLOBAL_CROP"
  --max-joint-step-deg "$MAX_JOINT_STEP_DEG"
  --limit-joint-step
  --max-tcp-step-m "$MAX_TCP_STEP_M"
  --min-tcp-z "$MIN_TCP_Z"
  --left-min-tcp-x "$LEFT_MIN_TCP_X"
  --right-min-tcp-x "$RIGHT_MIN_TCP_X"
  --workspace-limit-stop-count 1
  --urdf-path "$URDF_PATH"
  --sdk-limit-source "$SDK_LIMIT_SOURCE"
  --enforce-joint-limits
  --stop-on-joint-limit
  --stop-on-workspace-limit
  --gripper-open-threshold "$GRIPPER_OPEN_THRESHOLD"
  --gripper-close-threshold "$GRIPPER_CLOSE_THRESHOLD"
  --gripper-command-mode "$GRIPPER_COMMAND_MODE"
  --left-gripper-target-topic "$LEFT_GRIPPER_TARGET_TOPIC"
  --right-gripper-target-topic "$RIGHT_GRIPPER_TARGET_TOPIC"
  --gripper-target-closed "$GRIPPER_TARGET_CLOSED"
  --gripper-target-open "$GRIPPER_TARGET_OPEN"
  --warmup-inferences "$WARMUP_INFERENCES"
  --debug-dir "$DEBUG_DIR"
  --confirm-first-action
)
if [[ -n "$SUBTASK" ]]; then
  args+=(--subtask "$SUBTASK")
fi
if [[ -n "$SUBTASK_TOPIC" ]]; then
  args+=(--subtask-topic "$SUBTASK_TOPIC")
fi
if [[ "$DRY_RUN" == "true" || "$DRY_RUN" == "1" ]]; then
  args+=(--dry-run)
fi
if [[ "$APPLY_GRIPPER" == "true" || "$APPLY_GRIPPER" == "1" ]]; then
  args+=(--apply-gripper)
fi

echo "PI0.5 dual-arm joint-target inference (033k)"
echo "checkpoint          = $CHECKPOINT"
echo "dataset_root        = $DATASET_ROOT"
echo "tokenizer_path      = $TOKENIZER_PATH"
echo "task/subtask        = $TASK / ${SUBTASK:-<none>}"
if [[ -n "$SUBTASK_TOPIC" ]]; then
  echo "subtask_topic       = $SUBTASK_TOPIC"
fi
echo "output              = $LEFT_TARGET_TOPIC, $RIGHT_TARGET_TOPIC"
echo "steps/hz/replan     = $STEPS / $CONTROL_HZ / $REPLAN_STEPS"
echo "joint/TCP limit     = ${MAX_JOINT_STEP_DEG}deg / ${MAX_TCP_STEP_M}m"
echo "gripper mode        = $GRIPPER_COMMAND_MODE"
if [[ "$GRIPPER_COMMAND_MODE" == "target_opening" ]]; then
  echo "gripper targets     = $LEFT_GRIPPER_TARGET_TOPIC, $RIGHT_GRIPPER_TARGET_TOPIC; ${GRIPPER_TARGET_CLOSED}=closed, ${GRIPPER_TARGET_OPEN}=open"
else
  echo "gripper open/close  = >=${GRIPPER_OPEN_THRESHOLD} open; <${GRIPPER_CLOSE_THRESHOLD} close"
fi
echo "dry_run             = $DRY_RUN; apply_gripper=$APPLY_GRIPPER"
echo "report_dir          = $DEBUG_DIR"

exec "$PYTHON_BIN" "${args[@]}"
