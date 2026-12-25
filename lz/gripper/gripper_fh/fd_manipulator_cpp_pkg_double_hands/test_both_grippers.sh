#!/usr/bin/env bash
# Service-level smoke test for both grippers. Run while start_dual_grippers.sh is active.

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

for hand in left right; do
  echo "== ${hand} gripper =="
  "${PYTHON_BIN}" "${ROOT}/gripper/ros2_gripper_control.py" --hand "${hand}" --get-status || true
  "${PYTHON_BIN}" "${ROOT}/gripper/ros2_gripper_control.py" --hand "${hand}" --clear-error || true
  "${PYTHON_BIN}" "${ROOT}/gripper/ros2_gripper_control.py" --hand "${hand}" --open --speed "${GRIPPER_OPEN_SPEED:-500}" --watch 0.5 || true
  "${PYTHON_BIN}" "${ROOT}/gripper/ros2_gripper_control.py" --hand "${hand}" --close --speed "${GRIPPER_CLOSE_SPEED:-500}" --power "${GRIPPER_CLOSE_POWER:-800}" --watch 0.5 || true
  "${PYTHON_BIN}" "${ROOT}/gripper/ros2_gripper_control.py" --hand "${hand}" --open --speed "${GRIPPER_OPEN_SPEED:-500}" --watch 0.5 || true
done
