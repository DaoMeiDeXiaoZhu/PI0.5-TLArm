#!/usr/bin/env bash
# Record dual SpaceMouse raw Joy and converted cartesian delta topics to CSV.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${SPACEMOUSE_ROS_DISTRO:-jazzy}"
ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros-log}"
export ROS_LOG_DIR
mkdir -p "${ROS_LOG_DIR}"

_ros_setup="/opt/ros/${ROS_DISTRO}/setup.bash"
if [[ ! -f "${_ros_setup}" ]]; then
  echo "Missing ${_ros_setup}; set SPACEMOUSE_ROS_DISTRO if needed." >&2
  exit 1
fi

set +u
# shellcheck source=/dev/null
source "${_ros_setup}"
if [[ -f "${REPO_ROOT}/.install/setup.bash" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/.install/setup.bash"
fi
set -u

exec /usr/bin/python3 "${REPO_ROOT}/tools/record_spacemouse_control_data.py" "$@"
