#!/usr/bin/env bash
# RealSense color camera launcher for TCB705 VR data collection.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
CAMERA_PYTHON_BIN="${CAMERA_PYTHON_BIN:-/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python}"
GLOBAL_D455_SERIAL="${GLOBAL_D455_SERIAL:-}"
LEFT_D405_SERIAL="${LEFT_D405_SERIAL:-}"
RIGHT_D405_SERIAL="${RIGHT_D405_SERIAL:-}"
CAMERA_WIDTH="${CAMERA_WIDTH:-640}"
CAMERA_HEIGHT="${CAMERA_HEIGHT:-480}"
CAMERA_FPS="${CAMERA_FPS:-30}"
CAMERA_PROFILE="${CAMERA_PROFILE:-${CAMERA_WIDTH}x${CAMERA_HEIGHT}x${CAMERA_FPS}}"

if [[ ! -x "${CAMERA_PYTHON_BIN}" ]]; then
  echo "Missing CAMERA_PYTHON_BIN=${CAMERA_PYTHON_BIN}" >&2
  exit 1
fi

set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
set -u
export LD_LIBRARY_PATH="/home/ubuntu/miniconda3/envs/tl_lerobot/lib:/opt/ros/${ROS_DISTRO}/lib:${LD_LIBRARY_PATH:-}"
export GLOBAL_D455_SERIAL LEFT_D405_SERIAL RIGHT_D405_SERIAL
export CAMERA_WIDTH CAMERA_HEIGHT CAMERA_FPS CAMERA_PROFILE

if [[ "${1:-}" == "--list-devices" ]]; then
  exec "${CAMERA_PYTHON_BIN}" - <<'PY'
import sys

import pyrealsense2 as rs


def get(device, info):
    try:
        return str(device.get_info(info))
    except Exception:
        return ""


devices = list(rs.context().query_devices())
if not devices:
    print("No RealSense devices detected.")
    sys.exit(1)

for index, device in enumerate(devices):
    print(
        f"{index}: "
        f"name={get(device, rs.camera_info.name)} "
        f"serial={get(device, rs.camera_info.serial_number)} "
        f"usb={get(device, rs.camera_info.usb_type_descriptor)} "
        f"firmware={get(device, rs.camera_info.firmware_version)}"
    )
PY
fi

missing=()
[[ -n "${GLOBAL_D455_SERIAL}" ]] || missing+=("GLOBAL_D455_SERIAL")
[[ -n "${LEFT_D405_SERIAL}" ]] || missing+=("LEFT_D405_SERIAL")
[[ -n "${RIGHT_D405_SERIAL}" ]] || missing+=("RIGHT_D405_SERIAL")
if (( ${#missing[@]} > 0 )); then
  echo "Missing camera serial env var(s): ${missing[*]}" >&2
  echo "Run: ./start.sh --list-devices" >&2
  exit 1
fi

exec ros2 launch "${SCRIPT_DIR}/start_three_realsense.launch.py"
