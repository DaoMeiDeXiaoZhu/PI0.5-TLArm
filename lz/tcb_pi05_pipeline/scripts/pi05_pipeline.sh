#!/usr/bin/env bash
set -euo pipefail

# TCB710 + LeRobot PI0.5 单臂抓取放置流水线统一入口。
# 这个入口只负责路径、日志和参数归一；核心算法仍在 src/tcb_pi05/pipeline/ 中。

PIPELINE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$PIPELINE_ROOT/.." && pwd)"
PIPELINE_SRC="$PIPELINE_ROOT/src/tcb_pi05/pipeline"
LEROBOT_ROOT="$PIPELINE_ROOT/code/lerobot"
PI_ROOT="$PIPELINE_ROOT"
PI05_DEFAULT_NORMALIZATION_MAPPING='{"ACTION":"QUANTILES","STATE":"QUANTILES","VISUAL":"IDENTITY"}'

CONFIG_DIR="${CONFIG_DIR:-$PIPELINE_ROOT/configs}"
INFER_CONFIG="${INFER_CONFIG:-$CONFIG_DIR/infer/pi05_rollout_single_arm_joint_target.yaml}"
TASK_CONFIG="${TASK_CONFIG:-$CONFIG_DIR/task/single_arm_pick_place_joint_target.yaml}"
ROBOT_CONFIG="${ROBOT_CONFIG:-$CONFIG_DIR/robot/tcb710_single_arm.yaml}"
GRIPPER_CONFIG="${GRIPPER_CONFIG:-$CONFIG_DIR/gripper/eg2_4c2.yaml}"
TRAIN_CONFIG="${TRAIN_CONFIG:-$CONFIG_DIR/train/pi05_lora_single_arm_joint_target.yaml}"

load_config_defaults() {
  python3 - "$INFER_CONFIG" "$TASK_CONFIG" "$ROBOT_CONFIG" "$GRIPPER_CONFIG" "$TRAIN_CONFIG" <<'PY'
import json
import shlex
import sys
from pathlib import Path

import yaml


def load(path: str) -> dict:
    file = Path(path)
    if not file.exists():
        return {}
    with file.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data or {}


def get(data: dict, dotted: str):
    current = data
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def first(*values):
    for value in values:
        if value is not None:
            return value
    return None


def emit(name: str, value) -> None:
    if value is None:
        return
    if isinstance(value, list):
        value = ",".join(str(item) for item in value)
    elif isinstance(value, dict):
        value = json.dumps(value, separators=(",", ":"))
    elif isinstance(value, bool):
        value = "true" if value else "false"
    else:
        value = str(value)
    print(f"{name}={shlex.quote(value)}")


infer, task, robot, gripper, train = (load(path) for path in sys.argv[1:6])

emit("CFG_DATASET_ROOT", first(get(infer, "dataset.root"), get(task, "dataset.root"), get(train, "dataset.root")))
emit("CFG_DATASET_REPO_ID", first(get(infer, "dataset.repo_id"), get(task, "dataset.repo_id"), get(train, "dataset.repo_id")))
emit("CFG_TRAIN_DATASET_ROOT", get(train, "dataset.root"))
emit("CFG_TRAIN_DATASET_REPO_ID", get(train, "dataset.repo_id"))
emit("CFG_RUN_DIR", get(infer, "checkpoint.run_dir"))
emit("CFG_CHECKPOINT", get(infer, "checkpoint.checkpoint"))
emit("CFG_TASK", get(task, "language_instruction"))
emit("CFG_PIPELINE_TASK_NAME", get(task, "task_name"))

emit("CFG_ROLLOUT_DEVICE", get(infer, "runtime.device"))
emit("CFG_CONTROL_HZ", get(infer, "runtime.control_hz"))
emit("CFG_REPLAN_STEPS", get(infer, "runtime.replan_steps"))
emit("CFG_ROLLOUT_STEPS", get(infer, "runtime.steps"))
emit("CFG_MAX_POLICY_OBSERVATION_AGE_SEC", first(get(infer, "runtime.max_policy_observation_age_sec"), get(task, "safety.max_policy_observation_age_sec")))

emit("CFG_MAX_TRANSLATION_MM", first(get(infer, "safety.max_translation_mm"), get(task, "safety.max_translation_mm")))
emit("CFG_MAX_ROTATION_RAD", first(get(infer, "safety.max_rotation_rad"), get(task, "safety.max_rotation_rad")))
emit("CFG_MAX_JOINT_DELTA_DEG", first(get(infer, "safety.max_joint_delta_deg"), get(task, "safety.max_joint_delta_deg"), get(robot, "safety.max_joint_delta_deg")))
emit("CFG_JOINT_TARGET_SMOOTHING_ALPHA", first(get(infer, "safety.joint_target_smoothing_alpha"), get(task, "safety.joint_target_smoothing_alpha")))
emit("CFG_MAX_PUBLISHED_JOINT_STEP_DEG", first(get(infer, "safety.max_published_joint_step_deg"), get(task, "safety.max_published_joint_step_deg")))
emit("CFG_JOINT_TARGET_DEADBAND_DEG", first(get(infer, "safety.joint_target_deadband_deg"), get(task, "safety.joint_target_deadband_deg")))
emit("CFG_MAX_CONSECUTIVE_REJECTIONS", get(infer, "safety.max_consecutive_rejections"))
emit("CFG_CLOSE_CONFIRM_PLANS", first(get(infer, "safety.close_confirm_plans"), get(task, "safety.close_confirm_plans")))
emit("CFG_OPEN_CONFIRM_PLANS", first(get(infer, "safety.open_confirm_plans"), get(task, "safety.open_confirm_plans")))
emit("CFG_MIN_CLOSE_HOLD_STEPS", get(infer, "safety.min_close_hold_steps"))
emit("CFG_MIN_OPEN_HOLD_STEPS", get(infer, "safety.min_open_hold_steps"))
emit("CFG_GRIPPER_VOTE_STEPS", get(infer, "safety.gripper_vote_steps"))
emit("CFG_GRIPPER_VOTE_RATIO", get(infer, "safety.gripper_vote_ratio"))
emit("CFG_DISABLE_CLOSE_HEIGHT_GATE", get(infer, "safety.disable_close_height_gate"))
emit("CFG_STOP_AFTER_RELEASE_STEPS", first(get(infer, "safety.stop_after_release_steps"), get(task, "safety.stop_after_release_steps")))

emit("CFG_JOINT_STATE_TOPIC", get(robot, "topics.joint_state"))
emit("CFG_JOINT_TARGET_TOPIC", get(robot, "topics.joint_target"))
emit("CFG_GRIPPER_TOPIC", first(get(robot, "topics.gripper"), get(gripper, "gripper.ros_topic")))
emit("CFG_GRIPPER_FEEDBACK_POLL_SEC", get(gripper, "runtime.feedback_poll_sec"))
emit("CFG_MAX_GRIPPER_FEEDBACK_AGE_SEC", get(gripper, "runtime.max_feedback_age_sec"))

emit("CFG_POLICY_PATH", get(train, "model.pretrained_path"))
emit("CFG_OUTPUT_BASE", get(train, "output.checkpoint_dir"))
emit("CFG_TRAIN_STEPS", get(train, "train.steps"))
emit("CFG_TRAIN_BATCH_SIZE", get(train, "train.batch_size"))
emit("CFG_TRAIN_NUM_WORKERS", get(train, "train.num_workers"))
emit("CFG_TRAIN_PERSISTENT_WORKERS", get(train, "train.persistent_workers"))
emit("CFG_TRAIN_LOG_FREQ", get(train, "train.log_freq"))
emit("CFG_TRAIN_SAVE_FREQ", get(train, "train.save_freq"))
emit("CFG_TRAIN_EXCLUDE_EPISODES", get(train, "train.exclude_episodes"))
emit("CFG_TRAIN_PEFT_R", get(train, "lora.r"))
emit("CFG_TRAIN_PEFT_ALPHA", get(train, "lora.alpha"))
emit("CFG_TRAIN_POLICY_LR", get(train, "optimizer.policy_lr"))
emit("CFG_TRAIN_SCHEDULER_DECAY_LR", get(train, "optimizer.scheduler_decay_lr"))
emit("CFG_TRAIN_N_OBS_STEPS", get(train, "policy.n_obs_steps"))
emit("CFG_TRAIN_OBS_STEP_STRIDE", get(train, "policy.obs_step_stride"))
emit("CFG_TRAIN_CHUNK_SIZE", get(train, "policy.chunk_size"))
emit("CFG_TRAIN_N_ACTION_STEPS", get(train, "policy.n_action_steps"))
emit("CFG_TRAIN_GRIPPER_ACTION_INDEX", get(train, "policy.gripper_action_index"))
emit("CFG_TRAIN_GRIPPER_LOSS_WEIGHT", get(train, "policy.gripper_loss_weight"))
emit("CFG_TRAIN_NORMALIZATION_MAPPING", get(train, "policy.normalization_mapping"))
PY
}

eval "$(load_config_defaults)"

DATASET_ROOT="${DATASET_ROOT:-${CFG_DATASET_ROOT:-$PIPELINE_ROOT/data/lerobot_v3/single_arm_joint_target_state8_smooth_gripper}}"
DATASET_REPO_ID="${DATASET_REPO_ID:-${CFG_DATASET_REPO_ID:-local/tcb710_hdf5_joint_target_dual_d435_30hz_state8_smooth_gripper}}"
RUN_NAME="${RUN_NAME:-pi05_tcb710_joint_target_state8_obs1_30hz_r16_bs1_lr2.5e-5_100k}"
LATEST_RUN_NAME="${LATEST_RUN_NAME:-pi05_tcb710_joint_target_state8_obs1_30hz_r16_bs1_lr2.5e-5_100k}"
RUN_DIR="${RUN_DIR:-${CFG_RUN_DIR:-$PIPELINE_ROOT/outputs/lerobot/$LATEST_RUN_NAME}}"
CHECKPOINT="${CHECKPOINT:-${CFG_CHECKPOINT:-100000}}"
TASK="${TASK:-${CFG_TASK:-pick up snack and place it inside the yellow taped area}}"
PIPELINE_TASK_NAME="${PIPELINE_TASK_NAME:-${CFG_PIPELINE_TASK_NAME:-single_arm_pick_place}}"
ROLLOUT_DEVICE="${ROLLOUT_DEVICE:-${CFG_ROLLOUT_DEVICE:-cuda}}"
CONTROL_HZ="${CONTROL_HZ:-${CFG_CONTROL_HZ:-30}}"
REPLAN_STEPS="${REPLAN_STEPS:-${CFG_REPLAN_STEPS:-5}}"
ROLLOUT_STEPS="${ROLLOUT_STEPS:-${CFG_ROLLOUT_STEPS:-900}}"
MAX_POLICY_OBSERVATION_AGE_SEC="${MAX_POLICY_OBSERVATION_AGE_SEC:-${CFG_MAX_POLICY_OBSERVATION_AGE_SEC:-0.5}}"
MAX_TRANSLATION_MM="${MAX_TRANSLATION_MM:-${CFG_MAX_TRANSLATION_MM:-5.0}}"
MAX_ROTATION_RAD="${MAX_ROTATION_RAD:-${CFG_MAX_ROTATION_RAD:-0.05}}"
MAX_JOINT_DELTA_DEG="${MAX_JOINT_DELTA_DEG:-${CFG_MAX_JOINT_DELTA_DEG:-0.8,0.8,0.8,0.8,0.5,0.7,0.7}}"
JOINT_TARGET_SMOOTHING_ALPHA="${JOINT_TARGET_SMOOTHING_ALPHA:-${CFG_JOINT_TARGET_SMOOTHING_ALPHA:-1.0}}"
MAX_PUBLISHED_JOINT_STEP_DEG="${MAX_PUBLISHED_JOINT_STEP_DEG:-${CFG_MAX_PUBLISHED_JOINT_STEP_DEG:-0}}"
JOINT_TARGET_DEADBAND_DEG="${JOINT_TARGET_DEADBAND_DEG:-${CFG_JOINT_TARGET_DEADBAND_DEG:-0}}"
MAX_CONSECUTIVE_REJECTIONS="${MAX_CONSECUTIVE_REJECTIONS:-${CFG_MAX_CONSECUTIVE_REJECTIONS:-3}}"
CLOSE_CONFIRM_PLANS="${CLOSE_CONFIRM_PLANS:-${CFG_CLOSE_CONFIRM_PLANS:-3}}"
OPEN_CONFIRM_PLANS="${OPEN_CONFIRM_PLANS:-${CFG_OPEN_CONFIRM_PLANS:-3}}"
MIN_CLOSE_HOLD_STEPS="${MIN_CLOSE_HOLD_STEPS:-${CFG_MIN_CLOSE_HOLD_STEPS:-45}}"
MIN_OPEN_HOLD_STEPS="${MIN_OPEN_HOLD_STEPS:-${CFG_MIN_OPEN_HOLD_STEPS:-30}}"
GRIPPER_VOTE_STEPS="${GRIPPER_VOTE_STEPS:-${CFG_GRIPPER_VOTE_STEPS:-8}}"
GRIPPER_VOTE_RATIO="${GRIPPER_VOTE_RATIO:-${CFG_GRIPPER_VOTE_RATIO:-0.75}}"
DISABLE_CLOSE_HEIGHT_GATE="${DISABLE_CLOSE_HEIGHT_GATE:-${CFG_DISABLE_CLOSE_HEIGHT_GATE:-false}}"
STOP_AFTER_RELEASE_STEPS="${STOP_AFTER_RELEASE_STEPS:-${CFG_STOP_AFTER_RELEASE_STEPS:-150}}"
JOINT_STATE_TOPIC="${JOINT_STATE_TOPIC:-${CFG_JOINT_STATE_TOPIC:-/joint_states_single}}"
JOINT_TARGET_TOPIC="${JOINT_TARGET_TOPIC:-${CFG_JOINT_TARGET_TOPIC:-/teleop/joint_targets_single_left}}"
GRIPPER_TOPIC="${GRIPPER_TOPIC:-${CFG_GRIPPER_TOPIC:-/fd_robot/fd_gripper_single}}"
GRIPPER_FEEDBACK_TOPIC="${GRIPPER_FEEDBACK_TOPIC:-/fd_robot/manipulator/current_opening_single}"
TOP_IMAGE_TOPIC="${TOP_IMAGE_TOPIC:-/top_camera/color/image_raw}"
WRIST_IMAGE_TOPIC="${WRIST_IMAGE_TOPIC:-/wrist_camera/color/image_raw}"
MAX_IMAGE_AGE_SEC="${MAX_IMAGE_AGE_SEC:-0.5}"
IMAGE_READY_TIMEOUT_SEC="${IMAGE_READY_TIMEOUT_SEC:-8.0}"
GRIPPER_FEEDBACK_POLL_SEC="${GRIPPER_FEEDBACK_POLL_SEC:-${CFG_GRIPPER_FEEDBACK_POLL_SEC:-0.2}}"
MAX_GRIPPER_FEEDBACK_AGE_SEC="${MAX_GRIPPER_FEEDBACK_AGE_SEC:-${CFG_MAX_GRIPPER_FEEDBACK_AGE_SEC:-2.0}}"
POLICY_PATH="${POLICY_PATH:-${CFG_POLICY_PATH:-$PIPELINE_ROOT/cache/huggingface/pi05_base_tcb710_local}}"
OUTPUT_BASE="${OUTPUT_BASE:-${CFG_OUTPUT_BASE:-$PIPELINE_ROOT/outputs/lerobot}}"
TRAIN_STEPS="${TRAIN_STEPS:-${CFG_TRAIN_STEPS:-100000}}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-${CFG_TRAIN_BATCH_SIZE:-1}}"
TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-${CFG_TRAIN_NUM_WORKERS:-2}}"
TRAIN_PERSISTENT_WORKERS="${TRAIN_PERSISTENT_WORKERS:-${CFG_TRAIN_PERSISTENT_WORKERS:-true}}"
TRAIN_LOG_FREQ="${TRAIN_LOG_FREQ:-${CFG_TRAIN_LOG_FREQ:-10}}"
TRAIN_SAVE_FREQ="${TRAIN_SAVE_FREQ:-${CFG_TRAIN_SAVE_FREQ:-5000}}"
TRAIN_EXCLUDE_EPISODES="${TRAIN_EXCLUDE_EPISODES:-${CFG_TRAIN_EXCLUDE_EPISODES:-}}"
TRAIN_PEFT_R="${TRAIN_PEFT_R:-${CFG_TRAIN_PEFT_R:-16}}"
TRAIN_PEFT_ALPHA="${TRAIN_PEFT_ALPHA:-${CFG_TRAIN_PEFT_ALPHA:-32}}"
TRAIN_POLICY_LR="${TRAIN_POLICY_LR:-${CFG_TRAIN_POLICY_LR:-2.5e-5}}"
TRAIN_SCHEDULER_DECAY_LR="${TRAIN_SCHEDULER_DECAY_LR:-${CFG_TRAIN_SCHEDULER_DECAY_LR:-2.5e-6}}"
TRAIN_N_OBS_STEPS="${TRAIN_N_OBS_STEPS:-${CFG_TRAIN_N_OBS_STEPS:-1}}"
TRAIN_OBS_STEP_STRIDE="${TRAIN_OBS_STEP_STRIDE:-${CFG_TRAIN_OBS_STEP_STRIDE:-1}}"
TRAIN_CHUNK_SIZE="${TRAIN_CHUNK_SIZE:-${CFG_TRAIN_CHUNK_SIZE:-50}}"
TRAIN_N_ACTION_STEPS="${TRAIN_N_ACTION_STEPS:-${CFG_TRAIN_N_ACTION_STEPS:-50}}"
TRAIN_GRIPPER_ACTION_INDEX="${TRAIN_GRIPPER_ACTION_INDEX:-${CFG_TRAIN_GRIPPER_ACTION_INDEX:-7}}"
TRAIN_GRIPPER_LOSS_WEIGHT="${TRAIN_GRIPPER_LOSS_WEIGHT:-${CFG_TRAIN_GRIPPER_LOSS_WEIGHT:-1.0}}"
if [[ -z "${TRAIN_NORMALIZATION_MAPPING:-}" ]]; then
  if [[ -n "${CFG_TRAIN_NORMALIZATION_MAPPING:-}" ]]; then
    TRAIN_NORMALIZATION_MAPPING="$CFG_TRAIN_NORMALIZATION_MAPPING"
  else
    TRAIN_NORMALIZATION_MAPPING="$PI05_DEFAULT_NORMALIZATION_MAPPING"
  fi
fi
TRAIN_DATASET_ROOT="${TRAIN_DATASET_ROOT:-${CFG_TRAIN_DATASET_ROOT:-$DATASET_ROOT}}"
TRAIN_DATASET_REPO_ID="${TRAIN_DATASET_REPO_ID:-${CFG_TRAIN_DATASET_REPO_ID:-$DATASET_REPO_ID}}"
ROLLOUT_SCRIPT="${ROLLOUT_SCRIPT:-$PIPELINE_SRC/30_run_pi05_joint_target_rollout_tcb710.py}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_${PIPELINE_TASK_NAME}}"
RUN_ROOT="${RUN_ROOT:-$PIPELINE_ROOT/runs/$PIPELINE_TASK_NAME/$RUN_ID}"
LOG_DIR="$RUN_ROOT/logs"
ARTIFACT_DIR="$RUN_ROOT/artifacts"

DISABLE_CLOSE_HEIGHT_GATE_ARG=()
case "${DISABLE_CLOSE_HEIGHT_GATE,,}" in
  1|true|yes|on)
    DISABLE_CLOSE_HEIGHT_GATE_ARG=(--disable-close-height-gate)
    ;;
esac

export HF_HOME="${HF_HOME:-$PIPELINE_ROOT/cache/huggingface}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$PIPELINE_ROOT/data/lerobot_v3}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$PIPELINE_ROOT/cache/huggingface/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$PIPELINE_ROOT/cache/huggingface/transformers}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

usage() {
  cat <<EOF
Usage: $0 <preflight|camera-check|collect|check|replay-inspect|replay-arm|replay|replay-eef|train|offline-train|offline|driver|dry-run|arm-test|rollout>

默认数据集:
  $DATASET_ROOT

常用环境变量:
  DATASET_ROOT, DATASET_REPO_ID, RUN_DIR, CHECKPOINT, TASK, RUN_ID
  CONFIG_DIR, INFER_CONFIG, TASK_CONFIG, ROBOT_CONFIG, GRIPPER_CONFIG, TRAIN_CONFIG, ROLLOUT_SCRIPT
  TOP_IMAGE_TOPIC, WRIST_IMAGE_TOPIC, GRIPPER_FEEDBACK_TOPIC, MAX_IMAGE_AGE_SEC
  VAL_EPISODES, TRAIN_EPISODES, EPISODE, STEPS, DEBUG_DIR, REPLAY_LOG

说明:
  默认参数从 configs/*.yaml 读取；同名环境变量优先级更高。
  collect 需要另一个终端先启动 SpaceMouse 遥操作栈。
  rollout/dry-run/arm-test 需要另一个终端运行本入口的 driver 子命令，并保持相机图像话题在线。
EOF
}

ensure_run_dirs() {
  mkdir -p "$LOG_DIR" "$ARTIFACT_DIR"
}

run_logged() {
  local stage="$1"
  shift
  ensure_run_dirs
  local log_file="$LOG_DIR/${stage}.log"
  set +e
  {
    echo "========================================================================"
    echo "阶段: $stage"
    echo "时间: $(date --iso-8601=seconds)"
    echo "RUN_ID: $RUN_ID"
    echo "RUN_ROOT: $RUN_ROOT"
    echo "命令: $*"
    echo "========================================================================"
    "$@"
  } 2>&1 | tee "$log_file"
  local status="${PIPESTATUS[0]}"
  set -e
  echo "日志: $log_file"
  return "$status"
}

validation_episodes() {
  if [[ -n "${VAL_EPISODES:-}" ]]; then
    echo "$VAL_EPISODES"
    return
  fi
  echo ""
}

training_dataset_episodes_json() {
  local validation="$1"
  python3 - "$DATASET_ROOT/meta/info.json" "$validation" "$TRAIN_EXCLUDE_EPISODES" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    total = int(json.load(handle)["total_episodes"])

validation = {int(value) for value in sys.argv[2].split(",") if value}
excluded = {int(value) for value in sys.argv[3].split(",") if value}
invalid = sorted(index for index in validation | excluded if index < 0 or index >= total)
if invalid:
    raise SystemExit(f"Episode indices out of range 0..{total - 1}: {invalid}")

training = [
    index
    for index in range(total)
    if index not in validation and index not in excluded
]
if not training:
    raise SystemExit("No training episodes remain after validation/exclusion split")
print(json.dumps(training, separators=(",", ":")))
PY
}

training_episodes() {
  if [[ -n "${TRAIN_EPISODES:-}" ]]; then
    echo "$TRAIN_EPISODES"
    return
  fi
  local train_config="$RUN_DIR/checkpoints/$CHECKPOINT/pretrained_model/train_config.json"
  if [[ -f "$train_config" ]]; then
    python3 - "$train_config" "${MAX_TRAIN_OFFLINE_EPISODES:-10}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    config = json.load(handle)
limit = int(sys.argv[2])
episodes = config.get("dataset", {}).get("episodes")
if not episodes:
    raise SystemExit("checkpoint train_config.json does not contain dataset.episodes")
print(",".join(str(index) for index in episodes[:limit]))
PY
    return
  fi
  python3 - "$DATASET_ROOT/meta/info.json" "$(validation_episodes)" "${MAX_TRAIN_OFFLINE_EPISODES:-10}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    total = int(json.load(handle)["total_episodes"])
validation = {int(value) for value in sys.argv[2].split(",") if value}
limit = int(sys.argv[3])
training = [index for index in range(total) if index not in validation]
print(",".join(str(index) for index in training[:limit]))
PY
}

preflight() {
  local failed=0
  local required=(
    "$PIPELINE_SRC/28_collect_spacemouse_eef_delta_30hz_tcb710.py"
    "$PIPELINE_SRC/29_check_eef_delta_dataset_tcb710.py"
    "$PIPELINE_SRC/30_run_pi05_joint_target_rollout_tcb710.py"
    "$PIPELINE_SRC/30_run_pi05_eef_delta_rollout_tcb710.py"
    "$PIPELINE_SRC/31_offline_replay_pi05_eef_delta_tcb710.py"
    "$PIPELINE_SRC/32_replay_recorded_episode_tcb710.py"
    "$PIPELINE_SRC/34_replay_recorded_eef_actions_tcb710.py"
    "$PIPELINE_SRC/09_collect_spacemouse_episode_tcb710.py"
    "$PIPELINE_SRC/tcb710_eef_pipeline_common.py"
    "$PIPELINE_ROOT/scripts/40_train/00_train_pi05_lora_single_arm.sh"
    "$LEROBOT_ROOT/src"
    "/home/ubuntu/tl_xh/spacemouse_ros2/start_spacemouse_teleop_stack.sh"
    "/home/ubuntu/tl_xh/spacemouse_ros2/tl_kinematics/urdf/tcb710_ys.urdf"
  )
  for path in "${required[@]}"; do
    if [[ -e "$path" ]]; then
      echo "[PASS] $path"
    else
      echo "[FAIL] $path"
      failed=1
    fi
  done
  echo "pipeline_root=$PIPELINE_ROOT"
  echo "infer_config=$INFER_CONFIG"
  echo "task_config=$TASK_CONFIG"
  echo "robot_config=$ROBOT_CONFIG"
  echo "gripper_config=$GRIPPER_CONFIG"
  echo "train_config=$TRAIN_CONFIG"
  echo "dataset_root=$DATASET_ROOT"
  echo "repo_id=$DATASET_REPO_ID"
  echo "run_dir=$RUN_DIR"
  echo "checkpoint=$CHECKPOINT"
  echo "rollout_script=$ROLLOUT_SCRIPT"
  echo "control_hz=$CONTROL_HZ"
  echo "replan_steps=$REPLAN_STEPS"
  echo "rollout_steps=$ROLLOUT_STEPS"
  echo "max_joint_delta_deg=$MAX_JOINT_DELTA_DEG"
  echo "joint_target_smoothing_alpha=$JOINT_TARGET_SMOOTHING_ALPHA"
  echo "max_published_joint_step_deg=$MAX_PUBLISHED_JOINT_STEP_DEG"
  echo "joint_target_deadband_deg=$JOINT_TARGET_DEADBAND_DEG"
  echo "gripper_feedback_topic=$GRIPPER_FEEDBACK_TOPIC"
  echo "top_image_topic=$TOP_IMAGE_TOPIC"
  echo "wrist_image_topic=$WRIST_IMAGE_TOPIC"
  echo "max_image_age_sec=$MAX_IMAGE_AGE_SEC"
  echo "image_ready_timeout_sec=$IMAGE_READY_TIMEOUT_SEC"
  echo "max_gripper_feedback_age_sec=$MAX_GRIPPER_FEEDBACK_AGE_SEC"
  echo "close_confirm_plans=$CLOSE_CONFIRM_PLANS"
  echo "open_confirm_plans=$OPEN_CONFIRM_PLANS"
  echo "gripper_vote_steps=$GRIPPER_VOTE_STEPS"
  echo "gripper_vote_ratio=$GRIPPER_VOTE_RATIO"
  echo "disable_close_height_gate=$DISABLE_CLOSE_HEIGHT_GATE"
  echo "train_steps=$TRAIN_STEPS"
  echo "train_batch_size=$TRAIN_BATCH_SIZE"
  echo "train_log_freq=$TRAIN_LOG_FREQ"
  echo "train_exclude_episodes=${TRAIN_EXCLUDE_EPISODES:-<none>}"
  echo "train_gripper_action_index=$TRAIN_GRIPPER_ACTION_INDEX"
  echo "train_gripper_loss_weight=$TRAIN_GRIPPER_LOSS_WEIGHT"
  echo "run_root=$RUN_ROOT"
  return "$failed"
}

dataset_check() {
  local artifact_report="$1"
  local contract
  contract="$(
    python3 - "$DATASET_ROOT/meta/info.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    features = json.load(handle)["features"]
state = (features.get("observation.state") or {}).get("shape")
action = (features.get("action") or {}).get("shape")
if state == [8] and action == [8] and (features.get("debug.joints_rad") or {}).get("shape") == [7]:
    print("joint_target")
elif state == [10] and action == [7] and (features.get("debug.joints_deg") or {}).get("shape") == [7]:
    print("eef_delta")
else:
    raise SystemExit(f"Unsupported dataset contract for check: state={state}, action={action}")
PY
  )"
  if [[ "$contract" == "joint_target" ]]; then
    python "$PIPELINE_ROOT/src/tcb_pi05/pipeline/datatools/check_lerobot_v3_joint_delta_quality.py" \
      --dataset-root "$DATASET_ROOT" \
      --json-out "$DATASET_ROOT/meta/joint_target_quality_report.json"
    mkdir -p "$(dirname "$artifact_report")"
    cp "$DATASET_ROOT/meta/joint_target_quality_report.json" "$artifact_report"
  else
    python "$PIPELINE_SRC/29_check_eef_delta_dataset_tcb710.py" \
      --dataset-root "$DATASET_ROOT" \
      --repo-id "$DATASET_REPO_ID" \
      --strict
    mkdir -p "$(dirname "$artifact_report")"
    cp "$DATASET_ROOT/meta/eef_delta_quality_report.json" "$artifact_report"
  fi
  echo "质量报告副本: $artifact_report"
}

command="${1:-}"
case "$command" in
  preflight)
    run_logged preflight preflight
    ;;
  camera-check)
    run_logged camera-check python "$PIPELINE_SRC/06_step2_dual_d435_stability_test.py" \
      --duration "${DURATION:-30}" \
      --save-snapshots \
      --report-dir "${REPORT_DIR:-$ARTIFACT_DIR/camera_check}"
    ;;
  collect)
    run_logged collect python "$PIPELINE_SRC/28_collect_spacemouse_eef_delta_30hz_tcb710.py" \
      --dataset-root "$DATASET_ROOT" \
      --repo-id "$DATASET_REPO_ID" \
      --task "$TASK"
    ;;
  check)
    run_logged check dataset_check "${CHECK_REPORT:-$ARTIFACT_DIR/dataset_quality_report.json}"
    ;;
  replay-inspect)
    if [[ -z "${EPISODE:-}" ]]; then
      echo "请设置 EPISODE，例如: EPISODE=0 $0 replay-inspect" >&2
      exit 2
    fi
    run_logged replay-inspect python "$PIPELINE_SRC/32_replay_recorded_episode_tcb710.py" \
      --dataset-root "$DATASET_ROOT" --repo-id "$DATASET_REPO_ID" \
      --episode "$EPISODE"
    ;;
  replay-arm)
    if [[ -z "${EPISODE:-}" ]]; then
      echo "请设置 EPISODE，例如: EPISODE=0 $0 replay-arm" >&2
      exit 2
    fi
    run_logged replay-arm python "$PIPELINE_SRC/32_replay_recorded_episode_tcb710.py" \
      --dataset-root "$DATASET_ROOT" --repo-id "$DATASET_REPO_ID" \
      --episode "$EPISODE" --execute ${MOVE_TO_START:+--move-to-start} \
      --log "${REPLAY_LOG:-$ARTIFACT_DIR/replay_logs/episode_${EPISODE}_arm_$(date +%Y%m%d_%H%M%S).jsonl}"
    ;;
  replay)
    if [[ -z "${EPISODE:-}" ]]; then
      echo "请设置 EPISODE，例如: EPISODE=0 $0 replay" >&2
      exit 2
    fi
    run_logged replay python "$PIPELINE_SRC/32_replay_recorded_episode_tcb710.py" \
      --dataset-root "$DATASET_ROOT" --repo-id "$DATASET_REPO_ID" \
      --episode "$EPISODE" --execute --apply-gripper ${MOVE_TO_START:+--move-to-start} \
      --log "${REPLAY_LOG:-$ARTIFACT_DIR/replay_logs/episode_${EPISODE}_full_$(date +%Y%m%d_%H%M%S).jsonl}"
    ;;
  replay-eef)
    if [[ -z "${EPISODE:-}" ]]; then
      echo "请设置 EPISODE，例如: EPISODE=0 $0 replay-eef" >&2
      exit 2
    fi
    run_logged replay-eef python "$PIPELINE_SRC/34_replay_recorded_eef_actions_tcb710.py" \
      --dataset-root "$DATASET_ROOT" --repo-id "$DATASET_REPO_ID" \
      --episode "$EPISODE" --execute ${MOVE_TO_START_EEF:+--move-to-start-eef} ${APPLY_GRIPPER:+--apply-gripper} \
      --log "${REPLAY_LOG:-$ARTIFACT_DIR/replay_logs/episode_${EPISODE}_eef_$(date +%Y%m%d_%H%M%S).jsonl}"
    ;;
  train)
    DATASET_ROOT="$TRAIN_DATASET_ROOT"
    DATASET_REPO_ID="$TRAIN_DATASET_REPO_ID"
    run_logged train-precheck dataset_check "$ARTIFACT_DIR/dataset_quality_report_before_train.json"
    val="$(validation_episodes)"
    train_json="$(training_dataset_episodes_json "$val")"
    if [[ -n "$val" ]]; then
      echo "验证集 episodes: $val"
    else
      echo "验证集 episodes: <none, all episodes used for training>"
    fi
    echo "排除 episodes: ${TRAIN_EXCLUDE_EPISODES:-<none>}"
    echo "训练集 episodes JSON: $train_json"
    DATASET_ROOT="$DATASET_ROOT" \
    DATASET_REPO_ID="$DATASET_REPO_ID" \
    RUN_NAME="$RUN_NAME" \
    POLICY_PATH="$POLICY_PATH" \
    OUTPUT_BASE="$OUTPUT_BASE" \
    RUN_OUTPUT="${RUN_OUTPUT:-$OUTPUT_BASE/$RUN_NAME}" \
    DATASET_EPISODES="${DATASET_EPISODES:-$train_json}" \
    HELD_OUT_EPISODES="$val" \
    MODE=full \
    STEPS="${STEPS:-$TRAIN_STEPS}" \
    BATCH_SIZE="${BATCH_SIZE:-$TRAIN_BATCH_SIZE}" \
    SAVE_FREQ="${SAVE_FREQ:-$TRAIN_SAVE_FREQ}" \
    LOG_FREQ="${LOG_FREQ:-$TRAIN_LOG_FREQ}" \
    POLICY_LR="${POLICY_LR:-$TRAIN_POLICY_LR}" \
    SCHEDULER_DECAY_LR="${SCHEDULER_DECAY_LR:-$TRAIN_SCHEDULER_DECAY_LR}" \
    PEFT_R="${PEFT_R:-$TRAIN_PEFT_R}" \
    PEFT_ALPHA="${PEFT_ALPHA:-$TRAIN_PEFT_ALPHA}" \
    GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-false}" \
    NUM_WORKERS="${NUM_WORKERS:-$TRAIN_NUM_WORKERS}" \
    PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-$TRAIN_PERSISTENT_WORKERS}" \
    N_OBS_STEPS="${N_OBS_STEPS:-$TRAIN_N_OBS_STEPS}" \
    OBS_STEP_STRIDE="${OBS_STEP_STRIDE:-$TRAIN_OBS_STEP_STRIDE}" \
    CHUNK_SIZE="${CHUNK_SIZE:-$TRAIN_CHUNK_SIZE}" \
    N_ACTION_STEPS="${N_ACTION_STEPS:-$TRAIN_N_ACTION_STEPS}" \
    GRIPPER_ACTION_INDEX="${GRIPPER_ACTION_INDEX:-$TRAIN_GRIPPER_ACTION_INDEX}" \
    GRIPPER_LOSS_WEIGHT="${GRIPPER_LOSS_WEIGHT:-$TRAIN_GRIPPER_LOSS_WEIGHT}" \
    NORMALIZATION_MAPPING="${NORMALIZATION_MAPPING:-$TRAIN_NORMALIZATION_MAPPING}" \
    run_logged train bash "$PIPELINE_ROOT/scripts/40_train/00_train_pi05_lora_single_arm.sh"
    ;;
  offline)
    val="$(validation_episodes)"
    if [[ -z "$val" ]]; then
      echo "当前默认不切验证集，offline held-out 推理没有可用 episode。需要 held-out 时请显式设置 VAL_EPISODES。" >&2
      exit 2
    fi
    IFS=',' read -r -a episodes <<<"$val"
    run_logged offline python "$PIPELINE_SRC/31_offline_replay_pi05_eef_delta_tcb710.py" \
      --run-dir "$RUN_DIR" \
      --checkpoint "$CHECKPOINT" \
      --dataset-root "$DATASET_ROOT" \
      --repo-id "$DATASET_REPO_ID" \
      --episodes "${episodes[@]}" \
      --stride "${STRIDE:-2}" \
      --device "${OFFLINE_DEVICE:-cuda}" \
      --output-dir "${OFFLINE_OUTPUT_DIR:-$ARTIFACT_DIR/offline_replay}" \
      --require-held-out
    ;;
  offline-train)
    train_eps="$(training_episodes)"
    IFS=',' read -r -a episodes <<<"$train_eps"
    run_logged offline-train python "$PIPELINE_SRC/31_offline_replay_pi05_eef_delta_tcb710.py" \
      --run-dir "$RUN_DIR" \
      --checkpoint "$CHECKPOINT" \
      --dataset-root "$DATASET_ROOT" \
      --repo-id "$DATASET_REPO_ID" \
      --episodes "${episodes[@]}" \
      --stride "${STRIDE:-2}" \
      --device "${OFFLINE_DEVICE:-cuda}" \
      --output-dir "${OFFLINE_OUTPUT_DIR:-$ARTIFACT_DIR/offline_train_replay}"
    ;;
  driver)
    exec bash "$PIPELINE_SRC/start_tcb710_driver_only_for_pi05.sh"
    ;;
  dry-run)
    run_logged dry-run python "$ROLLOUT_SCRIPT" \
      --run-dir "$RUN_DIR" --checkpoint "$CHECKPOINT" \
      --dataset-root "$DATASET_ROOT" --repo-id "$DATASET_REPO_ID" \
      --task "$TASK" --device "$ROLLOUT_DEVICE" \
      --control-hz "$CONTROL_HZ" --replan-steps "$REPLAN_STEPS" \
      --max-policy-observation-age-sec "$MAX_POLICY_OBSERVATION_AGE_SEC" \
      --max-translation-mm "$MAX_TRANSLATION_MM" \
      --max-rotation-rad "$MAX_ROTATION_RAD" \
      --max-joint-delta-deg "$MAX_JOINT_DELTA_DEG" \
      --joint-target-smoothing-alpha "$JOINT_TARGET_SMOOTHING_ALPHA" \
      --max-published-joint-step-deg "$MAX_PUBLISHED_JOINT_STEP_DEG" \
      --joint-target-deadband-deg "$JOINT_TARGET_DEADBAND_DEG" \
      --max-consecutive-rejections "$MAX_CONSECUTIVE_REJECTIONS" \
      --close-confirm-plans "$CLOSE_CONFIRM_PLANS" \
      --open-confirm-plans "$OPEN_CONFIRM_PLANS" \
      --min-close-hold-steps "$MIN_CLOSE_HOLD_STEPS" \
      --min-open-hold-steps "$MIN_OPEN_HOLD_STEPS" \
      --gripper-vote-steps "$GRIPPER_VOTE_STEPS" \
      --gripper-vote-ratio "$GRIPPER_VOTE_RATIO" \
      "${DISABLE_CLOSE_HEIGHT_GATE_ARG[@]}" \
      --joint-state-topic "$JOINT_STATE_TOPIC" \
      --joint-target-topic "$JOINT_TARGET_TOPIC" \
      --gripper-topic "$GRIPPER_TOPIC" \
      --gripper-feedback-topic "$GRIPPER_FEEDBACK_TOPIC" \
      --top-image-topic "$TOP_IMAGE_TOPIC" \
      --wrist-image-topic "$WRIST_IMAGE_TOPIC" \
      --max-image-age-sec "$MAX_IMAGE_AGE_SEC" \
      --image-ready-timeout-sec "$IMAGE_READY_TIMEOUT_SEC" \
      --gripper-feedback-poll-sec "$GRIPPER_FEEDBACK_POLL_SEC" \
      --max-gripper-feedback-age-sec "$MAX_GRIPPER_FEEDBACK_AGE_SEC" \
      --dry-run \
      --debug-dir "${DEBUG_DIR:-$ARTIFACT_DIR/joint_target_rollout_debug/dry_run_$(date +%Y%m%d_%H%M%S)}"
    ;;
  arm-test)
    run_logged arm-test python "$ROLLOUT_SCRIPT" \
      --run-dir "$RUN_DIR" --checkpoint "$CHECKPOINT" \
      --dataset-root "$DATASET_ROOT" --repo-id "$DATASET_REPO_ID" \
      --task "$TASK" --device "$ROLLOUT_DEVICE" \
      --steps "${STEPS:-60}" \
      --control-hz "$CONTROL_HZ" --replan-steps "$REPLAN_STEPS" \
      --max-policy-observation-age-sec "$MAX_POLICY_OBSERVATION_AGE_SEC" \
      --max-translation-mm "$MAX_TRANSLATION_MM" \
      --max-rotation-rad "$MAX_ROTATION_RAD" \
      --max-joint-delta-deg "$MAX_JOINT_DELTA_DEG" \
      --joint-target-smoothing-alpha "$JOINT_TARGET_SMOOTHING_ALPHA" \
      --max-published-joint-step-deg "$MAX_PUBLISHED_JOINT_STEP_DEG" \
      --joint-target-deadband-deg "$JOINT_TARGET_DEADBAND_DEG" \
      --max-consecutive-rejections "$MAX_CONSECUTIVE_REJECTIONS" \
      --close-confirm-plans "$CLOSE_CONFIRM_PLANS" \
      --open-confirm-plans "$OPEN_CONFIRM_PLANS" \
      --min-close-hold-steps "$MIN_CLOSE_HOLD_STEPS" \
      --min-open-hold-steps "$MIN_OPEN_HOLD_STEPS" \
      --gripper-vote-steps "$GRIPPER_VOTE_STEPS" \
      --gripper-vote-ratio "$GRIPPER_VOTE_RATIO" \
      "${DISABLE_CLOSE_HEIGHT_GATE_ARG[@]}" \
      --joint-state-topic "$JOINT_STATE_TOPIC" \
      --joint-target-topic "$JOINT_TARGET_TOPIC" \
      --gripper-topic "$GRIPPER_TOPIC" \
      --gripper-feedback-topic "$GRIPPER_FEEDBACK_TOPIC" \
      --top-image-topic "$TOP_IMAGE_TOPIC" \
      --wrist-image-topic "$WRIST_IMAGE_TOPIC" \
      --max-image-age-sec "$MAX_IMAGE_AGE_SEC" \
      --image-ready-timeout-sec "$IMAGE_READY_TIMEOUT_SEC" \
      --gripper-feedback-poll-sec "$GRIPPER_FEEDBACK_POLL_SEC" \
      --max-gripper-feedback-age-sec "$MAX_GRIPPER_FEEDBACK_AGE_SEC" \
      --debug-dir "${DEBUG_DIR:-$ARTIFACT_DIR/joint_target_rollout_debug/arm_test_$(date +%Y%m%d_%H%M%S)}"
    ;;
  rollout)
    run_logged rollout python "$ROLLOUT_SCRIPT" \
      --run-dir "$RUN_DIR" --checkpoint "$CHECKPOINT" \
      --dataset-root "$DATASET_ROOT" --repo-id "$DATASET_REPO_ID" \
      --task "$TASK" --device "$ROLLOUT_DEVICE" \
      --steps "${STEPS:-$ROLLOUT_STEPS}" --apply-gripper \
      --control-hz "$CONTROL_HZ" --replan-steps "$REPLAN_STEPS" \
      --max-policy-observation-age-sec "$MAX_POLICY_OBSERVATION_AGE_SEC" \
      --max-translation-mm "$MAX_TRANSLATION_MM" \
      --max-rotation-rad "$MAX_ROTATION_RAD" \
      --max-joint-delta-deg "$MAX_JOINT_DELTA_DEG" \
      --joint-target-smoothing-alpha "$JOINT_TARGET_SMOOTHING_ALPHA" \
      --max-published-joint-step-deg "$MAX_PUBLISHED_JOINT_STEP_DEG" \
      --joint-target-deadband-deg "$JOINT_TARGET_DEADBAND_DEG" \
      --max-consecutive-rejections "$MAX_CONSECUTIVE_REJECTIONS" \
      --close-confirm-plans "$CLOSE_CONFIRM_PLANS" \
      --open-confirm-plans "$OPEN_CONFIRM_PLANS" \
      --min-close-hold-steps "$MIN_CLOSE_HOLD_STEPS" \
      --min-open-hold-steps "$MIN_OPEN_HOLD_STEPS" \
      --gripper-vote-steps "$GRIPPER_VOTE_STEPS" \
      --gripper-vote-ratio "$GRIPPER_VOTE_RATIO" \
      "${DISABLE_CLOSE_HEIGHT_GATE_ARG[@]}" \
      --stop-after-release-steps "$STOP_AFTER_RELEASE_STEPS" \
      --joint-state-topic "$JOINT_STATE_TOPIC" \
      --joint-target-topic "$JOINT_TARGET_TOPIC" \
      --gripper-topic "$GRIPPER_TOPIC" \
      --gripper-feedback-topic "$GRIPPER_FEEDBACK_TOPIC" \
      --top-image-topic "$TOP_IMAGE_TOPIC" \
      --wrist-image-topic "$WRIST_IMAGE_TOPIC" \
      --max-image-age-sec "$MAX_IMAGE_AGE_SEC" \
      --image-ready-timeout-sec "$IMAGE_READY_TIMEOUT_SEC" \
      --gripper-feedback-poll-sec "$GRIPPER_FEEDBACK_POLL_SEC" \
      --max-gripper-feedback-age-sec "$MAX_GRIPPER_FEEDBACK_AGE_SEC" \
      --debug-dir "${DEBUG_DIR:-$ARTIFACT_DIR/joint_target_rollout_debug/full_$(date +%Y%m%d_%H%M%S)}"
    ;;
  "")
    usage
    exit 2
    ;;
  *)
    usage
    exit 2
    ;;
esac
