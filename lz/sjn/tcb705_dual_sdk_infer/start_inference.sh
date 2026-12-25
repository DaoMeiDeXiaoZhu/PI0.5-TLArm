#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-${BASE_DIR}/config/default.json}"
POLICY_PYTHON="${POLICY_PYTHON:-/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python}"
BRIDGE_PYTHON="${BRIDGE_PYTHON:-/usr/bin/python3}"
SDK_PYTHON="${SDK_PYTHON:-/home/ubuntu/miniconda3/envs/xrobotoolkit310/bin/python}"
CHECKPOINT="${CHECKPOINT:-}"
DATASET_ROOT="${DATASET_ROOT:-}"
DATASET_REPO_ID="${DATASET_REPO_ID:-}"
BRIDGE_SCRIPT="${BRIDGE_SCRIPT:-${BASE_DIR}/src/tcb705_dual_sdk_infer/direct_bridge.py}"
POLICY_CONTRACT="${POLICY_CONTRACT:-joint}"
# Checkpoints trained as action = target - chunk-start state (gripper dims stay
# absolute). Only supported by the non-RTC policy_server.py path; combining with
# RTC=true is refused with a clear error (see rtc_policy_server.py).
RELATIVE_ACTIONS="${RELATIVE_ACTIONS:-false}"
LEROBOT_RELATIVE_ACTIONS="${LEROBOT_RELATIVE_ACTIONS:-false}"
STEPS="${STEPS:-}"
CONTROL_HZ="${CONTROL_HZ:-}"
EXECUTION_HORIZON="${EXECUTION_HORIZON:-}"
EEF_EXECUTION_BATCH="${EEF_EXECUTION_BATCH:-}"
MAX_JOINT_STEP_DEG="${MAX_JOINT_STEP_DEG:-}"
DRY_RUN="${DRY_RUN:-true}"
APPLY_GRIPPER="${APPLY_GRIPPER:-false}"
MANUAL_GRIPPER_CONTROL="${MANUAL_GRIPPER_CONTROL:-false}"
PRESERVE_GRIPPERS_ON_START="${PRESERVE_GRIPPERS_ON_START:-false}"
REQUIRE_GRIPPERS_OPEN_ON_START="${REQUIRE_GRIPPERS_OPEN_ON_START:-false}"
GRIPPER_OPEN_MIN_NORMALIZED="${GRIPPER_OPEN_MIN_NORMALIZED:-0.90}"
SHOW_CAMERAS="${SHOW_CAMERAS:-true}"
CAMERA_BACKEND="${CAMERA_BACKEND:-direct_realsense}"
IMAGE_RESIZE_MODE="${IMAGE_RESIZE_MODE:-pi05_pad}"
OFFLINE_GATE_PASSED="${OFFLINE_GATE_PASSED:-false}"
CUROBO_ENABLED="${CUROBO_ENABLED:-false}"
CUROBO_SELF_COLLISION="${CUROBO_SELF_COLLISION:-true}"
VR_STYLE_IK="${VR_STYLE_IK:-false}"
CUROBO_PYTHON="${CUROBO_PYTHON:-}"
USE_EXISTING_POLICY_SERVER="${USE_EXISTING_POLICY_SERVER:-false}"
CLOSE_HOLD_ENABLED="${CLOSE_HOLD_ENABLED:-false}"
CLOSE_HOLD_SIDES="${CLOSE_HOLD_SIDES:-both}"
CLOSE_TRIGGER_NORMALIZED="${CLOSE_TRIGGER_NORMALIZED:-0.05}"
CLOSE_COMPLETE_RAW="${CLOSE_COMPLETE_RAW:-30.0}"
CLOSE_MIN_HOLD_SEC="${CLOSE_MIN_HOLD_SEC:-2.0}"
CLOSE_TIMEOUT_SEC="${CLOSE_TIMEOUT_SEC:-8.0}"
CLOSE_GATE_POSITION_M="${CLOSE_GATE_POSITION_M:-0.02}"
RTC="${RTC:-false}"
RTC_FPS="${RTC_FPS:-30.0}"
RTC_EXECUTION_HORIZON="${RTC_EXECUTION_HORIZON:-16}"
RTC_MAX_GUIDANCE_WEIGHT="${RTC_MAX_GUIDANCE_WEIGHT:-10.0}"
RTC_QUEUE_THRESHOLD="${RTC_QUEUE_THRESHOLD:-40}"
RTC_NUM_INFERENCE_STEPS="${RTC_NUM_INFERENCE_STEPS:-10}"
RTC_ATTENTION_SCHEDULE="${RTC_ATTENTION_SCHEDULE:-EXP}"
RTC_EXECUTABLE_BLEND_STEPS="${RTC_EXECUTABLE_BLEND_STEPS:-16}"
RTC_OFFICIAL_SEMANTICS="${RTC_OFFICIAL_SEMANTICS:-false}"
RTC_PROCESS_FRONTEND="${RTC_PROCESS_FRONTEND:-false}"
# RL async mode (opt-in, off unless WEIGHTS_DIR is set): hot-reload actor weights pushed by an online RL
# learner between episodes. See tools/weight_receiver.py and tcb705_dual_sdk_infer/hot_reload.py.
WEIGHTS_DIR="${WEIGHTS_DIR:-}"
# RL episode recording (opt-in, off unless RL_RECORD_DIR is set): writes episode_*.npz for tools/upload_episodes.py.
RL_RECORD_DIR="${RL_RECORD_DIR:-}"
RL_POLICY_VERSION="${RL_POLICY_VERSION:-v000}"
WEIGHTS_MAX_REL_CHANGE="${WEIGHTS_MAX_REL_CHANGE:-0.10}"
# RECAP advantage tag in the actor prompt (positive|negative). Empty = plain production prompt.
PROMPT_ADVANTAGE="${PROMPT_ADVANTAGE:-}"
RTC_STATE_FEEDBACK_HZ="${RTC_STATE_FEEDBACK_HZ:-0}"
STREAM_POLICY_MODE="${STREAM_POLICY_MODE:-rtc}"
STREAM_TEMPORAL_BLEND_STEPS="${STREAM_TEMPORAL_BLEND_STEPS:-12}"
STREAM_TRAJECTORY_MODE="${STREAM_TRAJECTORY_MODE:-linear}"
STREAM_TARGET_ALPHA="${STREAM_TARGET_ALPHA:-1.0}"
STREAM_MAX_VELOCITY_DEG_S="${STREAM_MAX_VELOCITY_DEG_S:-45.0}"
STREAM_MAX_ACCELERATION_DEG_S2="${STREAM_MAX_ACCELERATION_DEG_S2:-300.0}"
STREAM_MAX_JERK_DEG_S3="${STREAM_MAX_JERK_DEG_S3:-3000.0}"
STREAM_RESPONSE_HZ="${STREAM_RESPONSE_HZ:-3.5}"
STREAM_MAX_CATCHUP_PERIODS="${STREAM_MAX_CATCHUP_PERIODS:-4.0}"
STREAM_PREFILL_ACTIONS="${STREAM_PREFILL_ACTIONS:-4}"
STREAM_ASYNC_GRIPPER="${STREAM_ASYNC_GRIPPER:-false}"
DAGGER_VR="${DAGGER_VR:-false}"
DAGGER_VR_HOST="${DAGGER_VR_HOST:-127.0.0.1}"
DAGGER_VR_PORT="${DAGGER_VR_PORT:-17051}"
DAGGER_VR_STALE_SEC="${DAGGER_VR_STALE_SEC:-0.5}"
DAGGER_RELEASE_GRACE_SEC="${DAGGER_RELEASE_GRACE_SEC:-0.25}"
DAGGER_TRANSLATION_SCALE="${DAGGER_TRANSLATION_SCALE:-0.95}"
DAGGER_ROTATION_SCALE="${DAGGER_ROTATION_SCALE:-0.48}"
DAGGER_POSE_LOWPASS_ALPHA="${DAGGER_POSE_LOWPASS_ALPHA:-0.75}"
DAGGER_GRIPPER_CLOSE_THRESHOLD="${DAGGER_GRIPPER_CLOSE_THRESHOLD:-0.5}"
LOCAL_MOTION_LOWPASS_ALPHA="${LOCAL_MOTION_LOWPASS_ALPHA:-0.90}"
LOCAL_MOTION_SPLINE_HORIZON_SAMPLES="${LOCAL_MOTION_SPLINE_HORIZON_SAMPLES:-1.5}"
RUN_DIR="${RUN_DIR:-}"

for executable in "$POLICY_PYTHON" "$BRIDGE_PYTHON" "$SDK_PYTHON"; do
  [[ -x "$executable" ]] || { echo "Python not executable: $executable" >&2; exit 2; }
done
[[ -f "$CONFIG" ]] || { echo "Missing config: $CONFIG" >&2; exit 2; }
if [[ "$IMAGE_RESIZE_MODE" != "pi05_pad" && "$IMAGE_RESIZE_MODE" != "stretch" ]]; then
  echo "IMAGE_RESIZE_MODE must be pi05_pad or stretch: $IMAGE_RESIZE_MODE" >&2
  exit 2
fi
if [[ "$CAMERA_BACKEND" != "direct_realsense" && "$CAMERA_BACKEND" != "ros_topic" ]]; then
  echo "CAMERA_BACKEND must be direct_realsense or ros_topic: $CAMERA_BACKEND" >&2
  exit 2
fi
if [[ "$DRY_RUN" != "true" && "$DRY_RUN" != "1" && "$OFFLINE_GATE_PASSED" != "true" && "$OFFLINE_GATE_PASSED" != "1" ]]; then
  echo "Live rollout blocked: set OFFLINE_GATE_PASSED=true only after offline validation." >&2
  exit 2
fi
if [[ "$CUROBO_ENABLED" == "true" || "$CUROBO_ENABLED" == "1" ]]; then
  if [[ -z "$CUROBO_PYTHON" ]]; then
    CUROBO_PYTHON="$("$POLICY_PYTHON" - "$CONFIG" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))['curobo']['python'])
PY
)"
  fi
  [[ -x "$CUROBO_PYTHON" ]] || { echo "cuRobo Python not executable: $CUROBO_PYTHON" >&2; exit 2; }
  CUROBO_ROOT="$("$POLICY_PYTHON" - "$CONFIG" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))['curobo']['root'])
PY
)"
  [[ -d "$CUROBO_ROOT" ]] || { echo "CUROBO_ROOT not found: $CUROBO_ROOT" >&2; exit 2; }
  while IFS= read -r collision_file; do
    [[ -n "$collision_file" ]] || continue
    [[ -f "$collision_file" ]] || { echo "cuRobo collision config not found: $collision_file" >&2; exit 2; }
  done < <("$POLICY_PYTHON" - "$CONFIG" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))['curobo']
print(c['left_collision_config'])
print(c['right_collision_config'])
PY
)
  PYTHONPATH="$CUROBO_ROOT${PYTHONPATH:+:${PYTHONPATH}}" "$CUROBO_PYTHON" -c 'import torch, curobo; assert torch.cuda.is_available(), "torch.cuda.is_available() is False"; print("cuRobo/CUDA preflight passed")'
fi

export PYTHONPATH="${BASE_DIR}/.python_bridge:${BASE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -z "$RUN_DIR" ]]; then
  RUN_SUFFIX=""
  [[ "$POLICY_CONTRACT" == "eef" ]] && RUN_SUFFIX="_eef"
  RUN_DIR="${BASE_DIR}/runs/$(date +%Y%m%d_%H%M%S)${RUN_SUFFIX}"
fi
READY_FILE="$(mktemp /tmp/tcb705_policy_ready.XXXXXX)"
rm -f "$READY_FILE"
SERVER_ARGS=("${BASE_DIR}/src/tcb705_dual_sdk_infer/policy_server.py" --config "$CONFIG" --ready-file "$READY_FILE")
SERVER_ARGS+=(--contract "$POLICY_CONTRACT")
[[ -n "$CHECKPOINT" ]] && SERVER_ARGS+=(--checkpoint "$CHECKPOINT")
[[ -n "$DATASET_ROOT" ]] && SERVER_ARGS+=(--dataset-root "$DATASET_ROOT")
[[ -n "$DATASET_REPO_ID" ]] && SERVER_ARGS+=(--repo-id "$DATASET_REPO_ID")
if [[ "$RELATIVE_ACTIONS" == "true" || "$RELATIVE_ACTIONS" == "1" ]]; then
  SERVER_ARGS+=(--relative-actions)
fi
if [[ "$LEROBOT_RELATIVE_ACTIONS" == "true" || "$LEROBOT_RELATIVE_ACTIONS" == "1" ]]; then
  [[ "$RTC" == "true" || "$RTC" == "1" ]] || { echo "LEROBOT_RELATIVE_ACTIONS needs the RTC server (RTC=true)" >&2; exit 2; }
  SERVER_ARGS+=(--lerobot-relative-actions)
fi
if [[ "$RTC" == "true" || "$RTC" == "1" ]]; then
  SERVER_ARGS[0]="${BASE_DIR}/src/tcb705_dual_sdk_infer/rtc_policy_server.py"
  SERVER_ARGS+=(--rtc-fps "$RTC_FPS")
  SERVER_ARGS+=(--rtc-execution-horizon "$RTC_EXECUTION_HORIZON")
  SERVER_ARGS+=(--rtc-max-guidance-weight "$RTC_MAX_GUIDANCE_WEIGHT")
  SERVER_ARGS+=(--rtc-queue-threshold "$RTC_QUEUE_THRESHOLD")
  SERVER_ARGS+=(--rtc-num-inference-steps "$RTC_NUM_INFERENCE_STEPS")
  SERVER_ARGS+=(--rtc-attention-schedule "$RTC_ATTENTION_SCHEDULE")
  SERVER_ARGS+=(--rtc-executable-blend-steps "$RTC_EXECUTABLE_BLEND_STEPS")
  if [[ "$RTC_OFFICIAL_SEMANTICS" == "true" || "$RTC_OFFICIAL_SEMANTICS" == "1" ]]; then
    SERVER_ARGS+=(--official-rtc-semantics)
  fi
  if [[ "$RTC_PROCESS_FRONTEND" == "true" || "$RTC_PROCESS_FRONTEND" == "1" ]]; then
    SERVER_ARGS+=(--process-isolated-action-frontend)
  fi
  if [[ -n "$WEIGHTS_DIR" ]]; then
    SERVER_ARGS+=(--weights-dir "$WEIGHTS_DIR" --weights-max-rel-change "$WEIGHTS_MAX_REL_CHANGE")
  fi
  if [[ -n "$PROMPT_ADVANTAGE" ]]; then
    SERVER_ARGS+=(--prompt-advantage "$PROMPT_ADVANTAGE")
  fi
  SERVER_ARGS+=(--stream-policy-mode "$STREAM_POLICY_MODE")
  SERVER_ARGS+=(--temporal-blend-steps "$STREAM_TEMPORAL_BLEND_STEPS")
  SERVER_ARGS+=(--diagnostic-log "${RUN_DIR}/policy_chunks.jsonl")
fi
SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  rm -f "$READY_FILE"
}
trap cleanup EXIT INT TERM

if [[ "$USE_EXISTING_POLICY_SERVER" == "true" || "$USE_EXISTING_POLICY_SERVER" == "1" ]]; then
  echo "Using existing policy server at $($POLICY_PYTHON - "$CONFIG" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))['policy']['zmq_address'])
PY
)"
else
  "$POLICY_PYTHON" "${SERVER_ARGS[@]}" &
  SERVER_PID=$!
  for _ in $(seq 1 180); do
    [[ -f "$READY_FILE" ]] && break
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "Policy server exited before becoming ready." >&2
      exit 2
    fi
    sleep 1
  done
  [[ -f "$READY_FILE" ]] || { echo "Timed out waiting for policy server model load." >&2; exit 2; }
fi

[[ -f "$BRIDGE_SCRIPT" ]] || { echo "Bridge script not found: $BRIDGE_SCRIPT" >&2; exit 2; }
BRIDGE_ARGS=("$BRIDGE_SCRIPT" --config "$CONFIG" --sdk-python "$SDK_PYTHON" --run-dir "$RUN_DIR")
BRIDGE_ARGS+=(--camera-backend "$CAMERA_BACKEND")
BRIDGE_ARGS+=(--image-resize-mode "$IMAGE_RESIZE_MODE")
[[ -n "$STEPS" ]] && BRIDGE_ARGS+=(--steps "$STEPS")
[[ -n "$CONTROL_HZ" ]] && BRIDGE_ARGS+=(--control-hz "$CONTROL_HZ")
[[ -n "$EXECUTION_HORIZON" ]] && BRIDGE_ARGS+=(--execution-horizon "$EXECUTION_HORIZON")
[[ -n "$EEF_EXECUTION_BATCH" ]] && BRIDGE_ARGS+=(--eef-execution-batch "$EEF_EXECUTION_BATCH")
[[ -n "$MAX_JOINT_STEP_DEG" ]] && BRIDGE_ARGS+=(--max-joint-step-deg "$MAX_JOINT_STEP_DEG")
if [[ "$POLICY_CONTRACT" == "eef" ]]; then
  BRIDGE_ARGS+=(--local-motion-lowpass-alpha "$LOCAL_MOTION_LOWPASS_ALPHA")
  BRIDGE_ARGS+=(--local-motion-spline-horizon-samples "$LOCAL_MOTION_SPLINE_HORIZON_SAMPLES")
fi
if [[ "$APPLY_GRIPPER" == "true" || "$APPLY_GRIPPER" == "1" ]]; then BRIDGE_ARGS+=(--apply-gripper); fi
if [[ "$MANUAL_GRIPPER_CONTROL" == "true" || "$MANUAL_GRIPPER_CONTROL" == "1" ]]; then
  BRIDGE_ARGS+=(--manual-gripper-control)
else
  BRIDGE_ARGS+=(--model-gripper-control)
fi
if [[ "$PRESERVE_GRIPPERS_ON_START" == "true" || "$PRESERVE_GRIPPERS_ON_START" == "1" ]]; then
  BRIDGE_ARGS+=(--preserve-grippers-on-start)
fi
if [[ "$REQUIRE_GRIPPERS_OPEN_ON_START" == "true" || "$REQUIRE_GRIPPERS_OPEN_ON_START" == "1" ]]; then
  BRIDGE_ARGS+=(--require-grippers-open-on-start)
  BRIDGE_ARGS+=(--gripper-open-min-normalized "$GRIPPER_OPEN_MIN_NORMALIZED")
fi
if [[ "$SHOW_CAMERAS" == "true" || "$SHOW_CAMERAS" == "1" ]]; then BRIDGE_ARGS+=(--show-cameras); fi
if [[ -n "$RL_RECORD_DIR" ]]; then
  BRIDGE_ARGS+=(--rl-record-dir "$RL_RECORD_DIR" --rl-policy-version "$RL_POLICY_VERSION")
fi
if [[ "${RECORD_EPISODE_VIDEO:-false}" == "true" || "${RECORD_EPISODE_VIDEO:-false}" == "1" ]]; then
  BRIDGE_ARGS+=(--record-episode-video)
  [[ -n "${RECORD_EPISODE_VIDEO_CAMERA:-}" ]] && BRIDGE_ARGS+=(--record-episode-video-camera "$RECORD_EPISODE_VIDEO_CAMERA")
fi
if [[ "$CUROBO_ENABLED" == "true" || "$CUROBO_ENABLED" == "1" ]]; then
  BRIDGE_ARGS+=(--enable-curobo --curobo-python "$CUROBO_PYTHON")
  if [[ "$CUROBO_SELF_COLLISION" != "true" && "$CUROBO_SELF_COLLISION" != "1" ]]; then
    BRIDGE_ARGS+=(--disable-self-collision)
  fi
  if [[ "$VR_STYLE_IK" == "true" || "$VR_STYLE_IK" == "1" ]]; then
    BRIDGE_ARGS+=(--vr-style-ik)
  fi
fi
if [[ "$DRY_RUN" == "true" || "$DRY_RUN" == "1" ]]; then BRIDGE_ARGS+=(--dry-run); else BRIDGE_ARGS+=(--execute); fi
if [[ "$CLOSE_HOLD_ENABLED" == "true" || "$CLOSE_HOLD_ENABLED" == "1" ]]; then
  BRIDGE_ARGS+=(--enable-close-hold)
  [[ -n "$CLOSE_HOLD_SIDES" ]] && BRIDGE_ARGS+=(--close-hold-sides "$CLOSE_HOLD_SIDES")
  [[ -n "$CLOSE_TRIGGER_NORMALIZED" ]] && BRIDGE_ARGS+=(--close-trigger-normalized "$CLOSE_TRIGGER_NORMALIZED")
  [[ -n "$CLOSE_COMPLETE_RAW" ]] && BRIDGE_ARGS+=(--close-complete-raw "$CLOSE_COMPLETE_RAW")
  [[ -n "$CLOSE_MIN_HOLD_SEC" ]] && BRIDGE_ARGS+=(--close-min-hold-sec "$CLOSE_MIN_HOLD_SEC")
  [[ -n "$CLOSE_TIMEOUT_SEC" ]] && BRIDGE_ARGS+=(--close-timeout-sec "$CLOSE_TIMEOUT_SEC")
  [[ -n "$CLOSE_GATE_POSITION_M" ]] && BRIDGE_ARGS+=(--close-gate-position-m "$CLOSE_GATE_POSITION_M")
fi
if [[ "$RTC" == "true" || "$RTC" == "1" ]]; then
  BRIDGE_ARGS+=(--rtc --rtc-fps "$RTC_FPS")
  BRIDGE_ARGS+=(--rtc-executable-blend-steps "$RTC_EXECUTABLE_BLEND_STEPS")
  BRIDGE_ARGS+=(--rtc-state-feedback-hz "$RTC_STATE_FEEDBACK_HZ")
  if [[ "$RTC_OFFICIAL_SEMANTICS" == "true" || "$RTC_OFFICIAL_SEMANTICS" == "1" ]]; then
    BRIDGE_ARGS+=(--rtc-official-semantics)
  fi
  BRIDGE_ARGS+=(--stream-policy-mode "$STREAM_POLICY_MODE")
  BRIDGE_ARGS+=(--stream-trajectory-mode "$STREAM_TRAJECTORY_MODE")
  BRIDGE_ARGS+=(--stream-target-alpha "$STREAM_TARGET_ALPHA")
  BRIDGE_ARGS+=(--stream-max-velocity-deg-s "$STREAM_MAX_VELOCITY_DEG_S")
  BRIDGE_ARGS+=(--stream-max-acceleration-deg-s2 "$STREAM_MAX_ACCELERATION_DEG_S2")
  BRIDGE_ARGS+=(--stream-max-jerk-deg-s3 "$STREAM_MAX_JERK_DEG_S3")
  BRIDGE_ARGS+=(--stream-response-hz "$STREAM_RESPONSE_HZ")
  BRIDGE_ARGS+=(--stream-max-catchup-periods "$STREAM_MAX_CATCHUP_PERIODS")
  BRIDGE_ARGS+=(--stream-prefill-actions "$STREAM_PREFILL_ACTIONS")
  if [[ "$STREAM_ASYNC_GRIPPER" == "true" || "$STREAM_ASYNC_GRIPPER" == "1" ]]; then
    BRIDGE_ARGS+=(--stream-async-gripper)
  fi
fi
if [[ "$DAGGER_VR" == "true" || "$DAGGER_VR" == "1" ]]; then
  BRIDGE_ARGS+=(--dagger-vr)
  BRIDGE_ARGS+=(--dagger-vr-host "$DAGGER_VR_HOST")
  BRIDGE_ARGS+=(--dagger-vr-port "$DAGGER_VR_PORT")
  BRIDGE_ARGS+=(--dagger-vr-stale-sec "$DAGGER_VR_STALE_SEC")
  BRIDGE_ARGS+=(--dagger-release-grace-sec "$DAGGER_RELEASE_GRACE_SEC")
  BRIDGE_ARGS+=(--dagger-translation-scale "$DAGGER_TRANSLATION_SCALE")
  BRIDGE_ARGS+=(--dagger-rotation-scale "$DAGGER_ROTATION_SCALE")
  BRIDGE_ARGS+=(--dagger-pose-lowpass-alpha "$DAGGER_POSE_LOWPASS_ALPHA")
  BRIDGE_ARGS+=(--dagger-gripper-close-threshold "$DAGGER_GRIPPER_CLOSE_THRESHOLD")
fi
echo "TCB705 direct-SDK inference: config=$CONFIG dry_run=$DRY_RUN"
"$BRIDGE_PYTHON" "${BRIDGE_ARGS[@]}"
