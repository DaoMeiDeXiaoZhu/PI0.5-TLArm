#!/usr/bin/env bash
# Isolated VR data-collection control path through the unified LocalMotion layer.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-${BASE_DIR}/config/default.json}"
BRIDGE_PYTHON="${BRIDGE_PYTHON:-/usr/bin/python3}"
SDK_PYTHON="${SDK_PYTHON:-/home/ubuntu/miniconda3/envs/xrobotoolkit310/bin/python}"
SPACEMOUSE_ROOT="${SPACEMOUSE_ROOT:-/home/ubuntu/lz/spacemouse_ros2}"
TL_KIN="${SPACEMOUSE_ROOT}/tl_kinematics"
XROBOTKIT_ROOT="${XROBOTKIT_ROOT:-/home/ubuntu/lz/xrobotoolkit_ws/XRoboToolkit-Teleop-Sample-Python}"
CAPTURE_SCRIPT="${CAPTURE_SCRIPT:-/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/TL_record.sh}"
CAPTURE_CONFIG="${TCB705_CAPTURE_CONFIG:-${BASE_DIR}/config/capture_config_VR_local_motion.yaml}"
IK_FILE="${TL_REFERENCE_IK_FILE:-/home/ubuntu/lz/tl_kinematics/tl_kinematics.py}"
REFERENCE_SDK_DIR="${TL_REFERENCE_NRC_SDK_DIR:-/home/ubuntu/lz/22.07/TCB_SDK/example/天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86}"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
IK_CONDA_ENV="${IK_CONDA_ENV:-tl_lerobot}"
VR_CONDA_ENV="${VR_CONDA_ENV:-xrobotoolkit310}"
CONDA_SH="${CONDA_SH:-/home/ubuntu/miniconda3/etc/profile.d/conda.sh}"
VR_UDP_HOST="${VR_UDP_HOST:-127.0.0.1}"
VR_UDP_PORT="${VR_UDP_PORT:-17051}"
VR_PUBLISH_HZ="${VR_PUBLISH_HZ:-100.0}"
CONTROL_HZ="${CONTROL_HZ:-100}"
STATE_PUBLISH_HZ="${STATE_PUBLISH_HZ:-30}"
SDK_FEEDBACK_HZ="${SDK_FEEDBACK_HZ:-${STATE_PUBLISH_HZ}}"
VR_MAPPING_CONTROL_HZ="${VR_MAPPING_CONTROL_HZ:-${CONTROL_HZ}}"
VR_MAPPING_SPLINE_ENABLED="${VR_MAPPING_SPLINE_ENABLED:-false}"
VR_MAPPING_SPLINE_HORIZON_SAMPLES="${VR_MAPPING_SPLINE_HORIZON_SAMPLES:-1.5}"
MAX_JOINT_STEP_DEG="${MAX_JOINT_STEP_DEG:-1.0}"
LOCAL_MOTION_LOWPASS_ALPHA="${LOCAL_MOTION_LOWPASS_ALPHA:-0.90}"
LOCAL_MOTION_SPLINE_HORIZON_SAMPLES="${LOCAL_MOTION_SPLINE_HORIZON_SAMPLES:-1.5}"
INPUT_STALE_TIMEOUT_SEC="${INPUT_STALE_TIMEOUT_SEC:-0.25}"
DRY_RUN="${DRY_RUN:-true}"
OFFLINE_GATE_PASSED="${OFFLINE_GATE_PASSED:-false}"
# Default to the old two-terminal workflow: this terminal owns VR/LocalMotion,
# while start_data_capture_local_motion.sh owns the interactive recorder.
# START_CAPTURE=true remains available as an explicit legacy combined mode.
START_CAPTURE="${START_CAPTURE:-false}"
VALIDATE_ONLY="${VALIDATE_ONLY:-false}"
ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/tcb705-local-motion-ros-log}"
export ROS_LOG_DIR
mkdir -p "$ROS_LOG_DIR"

required=("$CONFIG" "$CAPTURE_CONFIG" "$SDK_PYTHON" "$TL_KIN" "$XROBOTKIT_ROOT" "$CAPTURE_SCRIPT" "$IK_FILE" "$REFERENCE_SDK_DIR" "$CONDA_SH")
for path in "${required[@]}"; do [[ -e "$path" ]] || { echo "Missing: $path" >&2; exit 2; }; done

bridge_args=(
  "${BASE_DIR}/src/tcb705_dual_sdk_infer/ros_local_motion_bridge.py"
  --config "$CONFIG" --sdk-python "$SDK_PYTHON"
  --control-hz "$CONTROL_HZ" --sdk-feedback-hz "$SDK_FEEDBACK_HZ"
  --state-publish-hz "$STATE_PUBLISH_HZ"
  --max-joint-step-deg "$MAX_JOINT_STEP_DEG"
  --lowpass-alpha "$LOCAL_MOTION_LOWPASS_ALPHA"
  --spline-horizon-samples "$LOCAL_MOTION_SPLINE_HORIZON_SAMPLES"
  --input-stale-timeout-sec "$INPUT_STALE_TIMEOUT_SEC"
)
producer="${BASE_DIR}/src/tcb705_dual_sdk_infer/vr_local_motion_target_producer.py"
export PYTHONPATH="${BASE_DIR}/.python_bridge:${BASE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
vr_mapping_spline_args=()
case "${VR_MAPPING_SPLINE_ENABLED}" in
  true|1) vr_mapping_spline_args=(--vr-spline-enabled) ;;
  false|0) ;;
  *) echo "VR_MAPPING_SPLINE_ENABLED must be true/false or 1/0" >&2; exit 2 ;;
esac

if [[ "$VALIDATE_ONLY" == "true" || "$VALIDATE_ONLY" == "1" ]]; then
  "$BRIDGE_PYTHON" "${bridge_args[@]}" --validate-only
  set +u
  source "$CONDA_SH"
  conda activate "$IK_CONDA_ENV"
  source "/opt/ros/${ROS_DISTRO}/setup.bash"
  set -u
  PYTHONPATH="${TL_KIN}:${BASE_DIR}/src:${PYTHONPATH:-}" python3 "$producer" --validate-only
  bash -n "$CAPTURE_SCRIPT"
  echo "VALID: start_vr_capture_local_motion.sh"
  exit 0
fi
if [[ "$DRY_RUN" != "true" && "$DRY_RUN" != "1" && "$OFFLINE_GATE_PASSED" != "true" && "$OFFLINE_GATE_PASSED" != "1" ]]; then
  echo "Live VR capture blocked: set OFFLINE_GATE_PASSED=true after offline validation." >&2
  exit 2
fi

writer_pattern='eef_direct_bridge.py|direct_bridge.py|sdk_worker.py|arm_local_motion_sdk_worker.py|tl_vr_direct_sdk_teleop_dual.py|tl_reference_nrc_servoj_worker.py|tl_vr_curobo_direct_sdk_teleop_dual.py|go_home_dual.py|ros_local_motion_bridge.py|tl_driver'
if active_writers="$(pgrep -af "$writer_pattern" || true)" && [[ -n "$active_writers" ]]; then
  echo "Another arm SDK writer is already running; VR capture is blocked:" >&2
  echo "$active_writers" >&2
  exit 2
fi

pids=()
ready_file="$(mktemp /tmp/tcb705-capture-local-motion-ready.XXXXXX)"
rm -f "$ready_file"
cleanup() {
  local pid
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  rm -f "$ready_file"
}
trap cleanup EXIT INT TERM

set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
set -u
if [[ "$START_CAPTURE" == "true" || "$START_CAPTURE" == "1" ]]; then
  if ! topic_list="$(timeout 8s ros2 topic list --no-daemon)"; then
    echo "Unable to query ROS topics for capture preflight." >&2
    exit 2
  fi
  required_topics=(
    /global_camera/color/image_raw
    /left_wrist_camera/color/image_raw
    /right_wrist_camera/color/image_raw
    /fd_robot/manipulator/left_current_opening_left
    /fd_robot/manipulator/right_current_opening_right
  )
  for topic in "${required_topics[@]}"; do
    if ! grep -Fxq "$topic" <<<"$topic_list"; then
      echo "Capture prerequisite topic is missing: $topic" >&2
      echo "Start the existing three-camera and dual-gripper processes first." >&2
      exit 2
    fi
  done
fi
motion_mode=--dry-run
if [[ "$DRY_RUN" != "true" && "$DRY_RUN" != "1" ]]; then motion_mode=--execute; fi
"$BRIDGE_PYTHON" "${bridge_args[@]}" "$motion_mode" --ready-file "$ready_file" &
pids+=("$!")
for _ in $(seq 1 60); do
  [[ -f "$ready_file" ]] && break
  kill -0 "${pids[0]}" 2>/dev/null || { echo "LocalMotion bridge exited." >&2; exit 2; }
  sleep 1
done
[[ -f "$ready_file" ]] || { echo "Timed out waiting for LocalMotion bridge." >&2; exit 2; }

# XR controllers -> local UDP.
(
  set +u
  source "$CONDA_SH"
  conda activate "$VR_CONDA_ENV"
  export PYTHONPATH="${XROBOTKIT_ROOT}:${XROBOTKIT_ROOT}/dependencies/XRoboToolkit-PC-Service-Pybind:${PYTHONPATH:-}"
  cd "$TL_KIN"
  exec python3 tl_kinematics/tl_vr_xr_to_udp_delta_dual.py \
    --xrobotoolkit-root "$XROBOTKIT_ROOT" --udp-host "$VR_UDP_HOST" \
    --udp-port "$VR_UDP_PORT" --publish-hz "$VR_PUBLISH_HZ"
) &
pids+=("$!")
sleep 1

# UDP -> proven VR pose ROS topics.
(
  set +u
  source "$CONDA_SH"
  conda activate "$IK_CONDA_ENV"
  source "/opt/ros/${ROS_DISTRO}/setup.bash"
  export PYTHONPATH="${TL_KIN}:${PYTHONPATH:-}"
  cd "$TL_KIN"
  exec python3 tl_kinematics/tl_vr_udp_to_cartesian_delta_dual.py \
    --udp-host "$VR_UDP_HOST" --udp-port "$VR_UDP_PORT"
) &
pids+=("$!")

# Proven VR mapping/IK, patched only at its final SDK boundary to publish targets.
(
  set +u
  source "$CONDA_SH"
  conda activate "$IK_CONDA_ENV"
  source "/opt/ros/${ROS_DISTRO}/setup.bash"
  export PYTHONPATH="${TL_KIN}:${BASE_DIR}/src:${PYTHONPATH:-}"
  export DIRECT_VR_SPLINE_ENABLED="$VR_MAPPING_SPLINE_ENABLED"
  cd "$TL_KIN"
  exec python3 "$producer" \
    --reference-ik-file "$IK_FILE" --reference-sdk-dir "$REFERENCE_SDK_DIR" \
    --sdk-python "$SDK_PYTHON" --control-hz "$VR_MAPPING_CONTROL_HZ" \
    --state-publish-hz "$STATE_PUBLISH_HZ" \
    --actual-state-publish-hz "$STATE_PUBLISH_HZ" \
    --ik-retries 0 --vr-pose-lowpass-alpha 0.45 \
    "${vr_mapping_spline_args[@]}" \
    --vr-spline-horizon-samples "$VR_MAPPING_SPLINE_HORIZON_SAMPLES" \
    --vr-target-max-step-m 0.015 --vr-target-max-rot-step-rad 0.10 \
    --vr-joint-max-step-deg 5.0
) &
pids+=("$!")

sleep 2
for pid in "${pids[@]}"; do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "A VR/LocalMotion process exited during startup: pid=$pid" >&2
    exit 2
  fi
done

echo "VR capture LocalMotion is ready. Existing cameras and dual gripper drivers must already be running."
echo "Rates: VR=${VR_PUBLISH_HZ}Hz mapping/IK=${VR_MAPPING_CONTROL_HZ}Hz LocalMotion/servoJ=${CONTROL_HZ}Hz SDK-feedback=${SDK_FEEDBACK_HZ}Hz state-topics=${STATE_PUBLISH_HZ}Hz."
echo "Legacy EEF spline enabled=${VR_MAPPING_SPLINE_ENABLED}; bottom LocalMotion cubic remains enabled."
echo "Arm path: VR/IK -> joint target -> lowpass -> cubic -> exact CuRobo -> arms-only SDK."
if [[ "$START_CAPTURE" == "true" || "$START_CAPTURE" == "1" ]]; then
  TCB705_CAPTURE_CONFIG="$CAPTURE_CONFIG" "$CAPTURE_SCRIPT" double
else
  echo "This terminal is control-only. Start data recording in terminal 2 with:"
  echo "  ${BASE_DIR}/start_data_capture_local_motion.sh"
  wait -n "${pids[@]}"
fi
