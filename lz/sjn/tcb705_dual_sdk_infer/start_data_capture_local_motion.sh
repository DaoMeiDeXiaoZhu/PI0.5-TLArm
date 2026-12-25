#!/usr/bin/env bash
# Terminal-2 interactive recorder for the split VR LocalMotion workflow.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAPTURE_SCRIPT="${CAPTURE_SCRIPT:-/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/TL_record.sh}"
CAPTURE_CONFIG="${TCB705_CAPTURE_CONFIG:-${BASE_DIR}/config/capture_config_VR_local_motion.yaml}"
CAPTURE_MODE="${CAPTURE_MODE:-double}"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
VALIDATE_ONLY="${VALIDATE_ONLY:-false}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/tcb705-local-motion-ros-log}"
export ROS_LOG_DIR
mkdir -p "$ROS_LOG_DIR"

[[ -x "$CAPTURE_SCRIPT" ]] || { echo "Missing capture script: $CAPTURE_SCRIPT" >&2; exit 2; }
[[ -f "$CAPTURE_CONFIG" ]] || { echo "Missing capture config: $CAPTURE_CONFIG" >&2; exit 2; }
[[ "$CAPTURE_MODE" == "double" || "$CAPTURE_MODE" == "single" ]] || {
  echo "CAPTURE_MODE must be double or single; got: $CAPTURE_MODE" >&2
  exit 2
}

if [[ "$VALIDATE_ONLY" == "true" || "$VALIDATE_ONLY" == "1" ]]; then
  bash -n "$CAPTURE_SCRIPT"
  echo "VALID: start_data_capture_local_motion.sh (mode=${CAPTURE_MODE})"
  echo "Capture config: ${CAPTURE_CONFIG}"
  exit 0
fi

set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
set -u

required_topics=(
  /tlibot_vr_direct_sdk/actual_joint_states
  /tlibot_vr_direct_sdk/actual_arm_pose_left
  /tlibot_vr_direct_sdk/actual_arm_pose_right
  /fd_robot/manipulator/left_current_opening_left
  /fd_robot/manipulator/right_current_opening_right
  /global_camera/color/image_raw
  /left_wrist_camera/color/image_raw
  /right_wrist_camera/color/image_raw
)
TOPIC_WAIT_SEC="${TOPIC_WAIT_SEC:-20}"
deadline=$((SECONDS + TOPIC_WAIT_SEC))
missing_topics=()
while true; do
  topic_list="$(timeout 8s ros2 topic list --no-daemon 2>/dev/null || true)"
  missing_topics=()
  for topic in "${required_topics[@]}"; do
    if ! grep -Fxq "$topic" <<<"$topic_list"; then
      missing_topics+=("$topic")
    fi
  done
  if [[ "${#missing_topics[@]}" -eq 0 ]]; then
    break
  fi
  if (( SECONDS >= deadline )); then
    echo "Capture topics were not all discovered within ${TOPIC_WAIT_SEC}s:" >&2
    printf '  missing: %s\n' "${missing_topics[@]}" >&2
    echo "Keep terminal 1 VR/LocalMotion, three cameras, and dual gripper drivers running." >&2
    echo "Both terminals must use the same ROS_DOMAIN_ID (current: ${ROS_DOMAIN_ID:-0})." >&2
    exit 2
  fi
  echo "Waiting for ROS capture topics (${#missing_topics[@]} missing, ${TOPIC_WAIT_SEC}s timeout)..."
  sleep 1
done

if [[ "$PREFLIGHT_ONLY" == "true" || "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "PASS: all ${#required_topics[@]} capture topics are discoverable on ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}."
  exit 0
fi

echo "Capture terminal ready: mode=${CAPTURE_MODE}"
echo "Capture config: ${CAPTURE_CONFIG}"
echo "VR/LocalMotion logs remain in terminal 1."
TCB705_CAPTURE_CONFIG="$CAPTURE_CONFIG" exec "$CAPTURE_SCRIPT" "$CAPTURE_MODE"
