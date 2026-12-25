#!/usr/bin/env bash
# Read-only ROS viewer: global | left wrist | right wrist.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
VIEWER_PYTHON="${VIEWER_PYTHON:-/usr/bin/python3}"
VIEWER_SCRIPT="${BASE_DIR}/tools/view_three_cameras_live.py"
CONFIG="${CONFIG:-${BASE_DIR}/config/default.json}"
TOPIC_WAIT_SEC="${TOPIC_WAIT_SEC:-20}"
ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/tcb705-three-camera-viewer-ros-log}"
VALIDATE_ONLY="${VALIDATE_ONLY:-false}"

[[ -x "$VIEWER_PYTHON" ]] || { echo "Viewer Python is not executable: $VIEWER_PYTHON" >&2; exit 2; }
[[ -f "$VIEWER_SCRIPT" ]] || { echo "Viewer script is missing: $VIEWER_SCRIPT" >&2; exit 2; }
[[ -f "$CONFIG" ]] || { echo "Inference config is missing: $CONFIG" >&2; exit 2; }

if [[ "$VALIDATE_ONLY" == "true" || "$VALIDATE_ONLY" == "1" ]]; then
  "$VIEWER_PYTHON" -m py_compile "$VIEWER_SCRIPT"
  echo "VALID: view_three_cameras_live.sh"
  exit 0
fi

mkdir -p "$ROS_LOG_DIR"
export ROS_LOG_DIR
set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
set -u

topics=(
  /global_camera/color/image_raw
  /left_wrist_camera/color/image_raw
  /right_wrist_camera/color/image_raw
)
deadline=$((SECONDS + TOPIC_WAIT_SEC))
while true; do
  topic_list="$(timeout 8s ros2 topic list --no-daemon 2>/dev/null || true)"
  missing=()
  for topic in "${topics[@]}"; do
    grep -Fxq "$topic" <<<"$topic_list" || missing+=("$topic")
  done
  [[ "${#missing[@]}" -eq 0 ]] && break
  if (( SECONDS >= deadline )); then
    echo "Three-camera topics were not discovered within ${TOPIC_WAIT_SEC}s:" >&2
    printf '  missing: %s\n' "${missing[@]}" >&2
    echo "Start the existing ROS three-camera process first." >&2
    exit 2
  fi
  sleep 1
done

exec "$VIEWER_PYTHON" "$VIEWER_SCRIPT" \
  --config "$CONFIG" \
  --global-topic "${topics[0]}" \
  --left-topic "${topics[1]}" \
  --right-topic "${topics[2]}"
