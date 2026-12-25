#!/usr/bin/env bash
# Start two Inspire gripper driver nodes with left/right service and topic names.
#
# Defaults use Linux ttyUSB ports:
#   left:  /dev/ttyUSB0, protocol id=1
#   right: /dev/ttyUSB1, protocol id=1
#
# Override when needed:
#   LEFT_GRIPPER_DEV=/dev/ttyUSB1 RIGHT_GRIPPER_DEV=/dev/ttyUSB0 ./start_dual_grippers.sh

set -euo pipefail

WS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
UNDERLAY_SETUP="${UNDERLAY_SETUP:-/home/ubuntu/lz/gripper/gripper_single/install/setup.bash}"
OVERLAY_SETUP="${WS_ROOT}/install/setup.bash"

LEFT_GRIPPER_DEV="${LEFT_GRIPPER_DEV:-/dev/ttyUSB0}"
RIGHT_GRIPPER_DEV="${RIGHT_GRIPPER_DEV:-/dev/ttyUSB1}"
LEFT_GRIPPER_ID="${LEFT_GRIPPER_ID:-1}"
RIGHT_GRIPPER_ID="${RIGHT_GRIPPER_ID:-1}"
GRIPPER_BAUDRATE="${GRIPPER_BAUDRATE:-115200}"
GRIPPER_CLOSE_SPEED="${GRIPPER_CLOSE_SPEED:-500}"
GRIPPER_CLOSE_POWER="${GRIPPER_CLOSE_POWER:-800}"
GRIPPER_OPEN_SPEED="${GRIPPER_OPEN_SPEED:-500}"
GRIPPER_PUBLISH_OPENING="${GRIPPER_PUBLISH_OPENING:-true}"
GRIPPER_OPENING_HZ="${GRIPPER_OPENING_HZ:-30.0}"

_list_serial_devices() {
  echo "Available serial devices:" >&2
  local devices=(/dev/ttyACM* /dev/ttyUSB*)
  local existing=()
  local dev
  for dev in "${devices[@]}"; do
    [[ -e "${dev}" ]] && existing+=("${dev}")
  done
  if ((${#existing[@]})); then
    ls -l "${existing[@]}" >&2
  else
    echo "  none under /dev/ttyACM* or /dev/ttyUSB*" >&2
  fi
  if [[ -d /dev/serial/by-id ]]; then
    echo "Stable serial names:" >&2
    ls -l /dev/serial/by-id/* 2>/dev/null >&2 || true
  fi
  if [[ -d /dev/serial/by-path ]]; then
    echo "Stable serial paths:" >&2
    ls -l /dev/serial/by-path/* 2>/dev/null >&2 || true
  fi
}

_check_serial_device() {
  local label="$1"
  local dev="$2"

  if [[ ! -e "${dev}" ]]; then
    echo "[dual grippers] ${label} device does not exist: ${dev}" >&2
    _list_serial_devices
    exit 1
  fi

  if [[ ! -r "${dev}" || ! -w "${dev}" ]]; then
    echo "[dual grippers] ${label} device is not readable/writable by $(id -un): ${dev}" >&2
    ls -l "${dev}" >&2 || true
    echo "Fix permission, for example:" >&2
    echo "  sudo usermod -a -G dialout $(id -un)" >&2
    echo "Then log out and back in, or reboot. Temporary test: sudo chmod a+rw ${dev}" >&2
    exit 1
  fi
}

if [[ ! -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]]; then
  echo "Missing /opt/ros/${ROS_DISTRO}/setup.bash" >&2
  exit 1
fi
if [[ ! -f "${UNDERLAY_SETUP}" ]]; then
  echo "Missing ${UNDERLAY_SETUP}; build gripper_single first or set UNDERLAY_SETUP." >&2
  exit 1
fi
if [[ ! -f "${OVERLAY_SETUP}" ]]; then
  echo "Missing ${OVERLAY_SETUP}; build this workspace first:" >&2
  echo "  cd ${WS_ROOT}" >&2
  echo "  source /opt/ros/${ROS_DISTRO}/setup.bash" >&2
  echo "  source ${UNDERLAY_SETUP}" >&2
  echo "  colcon build --symlink-install" >&2
  exit 1
fi

set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
source "${UNDERLAY_SETUP}"
source "${OVERLAY_SETUP}"
set -u

export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros-log}"
mkdir -p "${ROS_LOG_DIR}"

_check_serial_device "left" "${LEFT_GRIPPER_DEV}"
_check_serial_device "right" "${RIGHT_GRIPPER_DEV}"

echo "[dual grippers] left=${LEFT_GRIPPER_DEV} id=${LEFT_GRIPPER_ID}"
echo "[dual grippers] right=${RIGHT_GRIPPER_DEV} id=${RIGHT_GRIPPER_ID}"
echo "[dual grippers] publish_opening=${GRIPPER_PUBLISH_OPENING}"
echo "[dual grippers] opening_publish_hz=${GRIPPER_OPENING_HZ}"

exec ros2 launch fd_manipulator_cpp_pkg fd_manipulator_cpp.launch.py \
  left_dev:="${LEFT_GRIPPER_DEV}" \
  right_dev:="${RIGHT_GRIPPER_DEV}" \
  left_id:="${LEFT_GRIPPER_ID}" \
  right_id:="${RIGHT_GRIPPER_ID}" \
  baudrate:="${GRIPPER_BAUDRATE}" \
  close_speed:="${GRIPPER_CLOSE_SPEED}" \
  close_power:="${GRIPPER_CLOSE_POWER}" \
  open_speed:="${GRIPPER_OPEN_SPEED}" \
  publish_opening:="${GRIPPER_PUBLISH_OPENING}" \
  opening_publish_hz:="${GRIPPER_OPENING_HZ}" \
  opening_poll_hz:="${GRIPPER_OPENING_HZ}"
