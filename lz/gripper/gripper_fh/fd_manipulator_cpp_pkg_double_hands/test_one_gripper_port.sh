#!/usr/bin/env bash
# Start one gripper node on one serial port and send open/close commands to it.
#
# Usage:
#   TEST_HAND=left  TEST_DEV=/dev/ttyUSB0 ./test_one_gripper_port.sh
#   TEST_HAND=right TEST_DEV=/dev/ttyUSB1 ./test_one_gripper_port.sh

set -euo pipefail

ROOT="/home/ubuntu/lz"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3}"
TEST_HAND="${TEST_HAND:-right}"
TEST_DEV="${TEST_DEV:-/dev/ttyUSB0}"
TEST_ID="${TEST_ID:-1}"
GRIPPER_BAUDRATE="${GRIPPER_BAUDRATE:-115200}"
GRIPPER_CLOSE_SPEED="${GRIPPER_CLOSE_SPEED:-500}"
GRIPPER_CLOSE_POWER="${GRIPPER_CLOSE_POWER:-800}"
GRIPPER_OPEN_SPEED="${GRIPPER_OPEN_SPEED:-500}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros-log}"
mkdir -p "${ROS_LOG_DIR}"

if [[ "${TEST_HAND}" != "left" && "${TEST_HAND}" != "right" ]]; then
  echo "TEST_HAND must be left or right" >&2
  exit 1
fi
if [[ ! -e "${TEST_DEV}" ]]; then
  echo "Missing serial device: ${TEST_DEV}" >&2
  ls -l /dev/ttyUSB* /dev/ttyACM* 2>/dev/null || true
  exit 1
fi

set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
source "${ROOT}/gripper/gripper_single/install/setup.bash"
source "${ROOT}/gripper/gripper_fh/fd_manipulator_cpp_pkg_double_hands/install/setup.bash"
set -u

node_name="fd_manipulator_node_${TEST_HAND}"
prefix="${TEST_HAND}_"

echo "[one gripper test] hand=${TEST_HAND} dev=${TEST_DEV} id=${TEST_ID}"
echo "[one gripper test] Watch which physical gripper moves."

ros2 run fd_manipulator_cpp_pkg fd_manipulator_node \
  --ros-args \
  -r __node:="${node_name}" \
  -p prefix:="${prefix}" \
  -p dev:="${TEST_DEV}" \
  -p id:="${TEST_ID}" \
  -p baudrate:="${GRIPPER_BAUDRATE}" \
  -p close_speed:="${GRIPPER_CLOSE_SPEED}" \
  -p close_power:="${GRIPPER_CLOSE_POWER}" \
  -p open_speed:="${GRIPPER_OPEN_SPEED}" &

node_pid=$!
cleanup() {
  kill "${node_pid}" 2>/dev/null || true
  wait "${node_pid}" 2>/dev/null || true
}
trap cleanup EXIT

sleep 1.5

"${PYTHON_BIN}" "${ROOT}/gripper/ros2_gripper_control.py" --hand "${TEST_HAND}" --open --speed "${GRIPPER_OPEN_SPEED}" --watch 0.5 || true
sleep 0.5
"${PYTHON_BIN}" "${ROOT}/gripper/ros2_gripper_control.py" --hand "${TEST_HAND}" --close --speed "${GRIPPER_CLOSE_SPEED}" --power "${GRIPPER_CLOSE_POWER}" --watch 0.5 || true
sleep 0.5
"${PYTHON_BIN}" "${ROOT}/gripper/ros2_gripper_control.py" --hand "${TEST_HAND}" --open --speed "${GRIPPER_OPEN_SPEED}" --watch 0.5 || true

echo "[one gripper test] Done. Stop this script with Ctrl-C if it is still running."
