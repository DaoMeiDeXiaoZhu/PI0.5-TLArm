#!/usr/bin/env bash
# Run a focused service-level smoke test for the right gripper node.

set -euo pipefail

ROOT="/home/ubuntu/lz"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros-log}"
mkdir -p "${ROS_LOG_DIR}"

set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
source "${ROOT}/gripper/gripper_single/install/setup.bash"
source "${ROOT}/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands/install/setup.bash"
set -u

"${PYTHON_BIN}" "${ROOT}/gripper/ros2_gripper_control.py" --hand right --gripper-id "${RIGHT_GRIPPER_ID:-1}" --get-status
"${PYTHON_BIN}" "${ROOT}/gripper/ros2_gripper_control.py" --hand right --gripper-id "${RIGHT_GRIPPER_ID:-1}" --clear-error
"${PYTHON_BIN}" "${ROOT}/gripper/ros2_gripper_control.py" --hand right --gripper-id "${RIGHT_GRIPPER_ID:-1}" --open --speed "${GRIPPER_OPEN_SPEED:-500}" --watch 1.0
"${PYTHON_BIN}" "${ROOT}/gripper/ros2_gripper_control.py" --hand right --gripper-id "${RIGHT_GRIPPER_ID:-1}" --close --speed "${GRIPPER_CLOSE_SPEED:-500}" --power "${GRIPPER_CLOSE_POWER:-800}" --watch 1.0
"${PYTHON_BIN}" "${ROOT}/gripper/ros2_gripper_control.py" --hand right --gripper-id "${RIGHT_GRIPPER_ID:-1}" --open --speed "${GRIPPER_OPEN_SPEED:-500}" --watch 1.0
