#!/usr/bin/env bash
# Native PXREA teleop path:
# tl_robot_ros2_ascii tl_driver -> colleague original tl_teleop -> /tl_driver/set_servoj_pos.
#
# This is intentionally separate from the dual SpaceMouse/Pico/PXREA bridge scripts.
# Stop any other /tl_driver stack before using this script.

set -euo pipefail

ROS_DISTRO="${SPACEMOUSE_ROS_DISTRO:-jazzy}"
TL_ASCII_WS="${TL_ASCII_WS:-/home/ubuntu/lz/tl_robot_ros2_ascii}"
TL_TELEOP_WS="${TL_TELEOP_WS:-/home/ubuntu/lz/tl_robot_ros2_cpp_tl_teleop}"
PXREA_ARM_TYPE="${PXREA_ARM_TYPE:-tcb705}"
PXREA_ARM_IP="${PXREA_ARM_IP:-192.0.2.13}"
PXREA_ARM_PORT="${PXREA_ARM_PORT:-6001}"
PXREA_ARM_PORT_AUX="${PXREA_ARM_PORT_AUX:-7000}"
PXREA_TELEOP_CONFIG="${PXREA_TELEOP_CONFIG:-${TL_TELEOP_WS}/install/tl_teleop/share/tl_teleop/config/tl_teleop_7axis_config.yaml}"
PXREA_SERVICE_DIR="${PXREA_SERVICE_DIR:-/opt/apps/roboticsservice}"
PXREA_START_SERVICE="${PXREA_START_SERVICE:-0}"
PXREA_POS_SCALE="${PXREA_POS_SCALE:-0.5}"
PXREA_POS_DEADZONE="${PXREA_POS_DEADZONE:-0.005}"
PXREA_MAX_POS_DELTA_MM="${PXREA_MAX_POS_DELTA_MM:-300.0}"
PXREA_SERVO_SPEED="${PXREA_SERVO_SPEED:-25.0}"
PXREA_DRIVER_READY_TIMEOUT_SEC="${PXREA_DRIVER_READY_TIMEOUT_SEC:-45}"
ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros-log}"
PXREA_RUNTIME_DIR="${PXREA_RUNTIME_DIR:-/home/ubuntu/lz/spacemouse_ros2/runtime}"
export ROS_LOG_DIR
mkdir -p "${ROS_LOG_DIR}"
mkdir -p "${PXREA_RUNTIME_DIR}"
_driver_override=""

_cleanup_jobs() {
  local p
  for p in $(jobs -p 2>/dev/null || true); do
    kill "$p" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap _cleanup_jobs INT TERM EXIT

_ros_setup="/opt/ros/${ROS_DISTRO}/setup.bash"
if [[ ! -f "${_ros_setup}" ]]; then
  echo "Missing ${_ros_setup}; set SPACEMOUSE_ROS_DISTRO if needed." >&2
  exit 1
fi

_tl_ascii_setup="${TL_ASCII_WS}/install/setup.bash"
if [[ ! -f "${_tl_ascii_setup}" ]]; then
  echo "Missing ${_tl_ascii_setup}; set TL_ASCII_WS if needed." >&2
  exit 1
fi

_tl_teleop_setup="${TL_TELEOP_WS}/install/setup.bash"
if [[ ! -f "${_tl_teleop_setup}" ]]; then
  echo "Missing ${_tl_teleop_setup}; build colleague tl_teleop first:" >&2
  echo "  cd ${TL_TELEOP_WS} && source ${_ros_setup} && source ${_tl_ascii_setup} && colcon build --packages-select tl_teleop --symlink-install" >&2
  exit 1
fi

if [[ ! -f "${PXREA_TELEOP_CONFIG}" ]]; then
  echo "Missing PXREA_TELEOP_CONFIG=${PXREA_TELEOP_CONFIG}" >&2
  exit 1
fi

_arm_config="${TL_ASCII_WS}/install/tl_driver/share/tl_driver/config/tl_${PXREA_ARM_TYPE}_config.yaml"
if [[ ! -f "${_arm_config}" ]]; then
  echo "Missing driver config ${_arm_config}; set PXREA_ARM_TYPE or TL_ASCII_WS." >&2
  exit 1
fi

_ros_env() {
  set +u
  # shellcheck source=/dev/null
  source "${_ros_setup}"
  # shellcheck source=/dev/null
  source "${_tl_ascii_setup}"
  # shellcheck source=/dev/null
  source "${_tl_teleop_setup}"
}

echo "[pxrea native] Full native colleague path"
echo "[pxrea native] driver=${TL_ASCII_WS}, teleop=${TL_TELEOP_WS}"
echo "[pxrea native] arm_type=${PXREA_ARM_TYPE}, arm_ip=${PXREA_ARM_IP}:${PXREA_ARM_PORT}, aux=${PXREA_ARM_PORT_AUX}"
echo "[pxrea native] teleop config=${PXREA_TELEOP_CONFIG}"
echo "[pxrea native] IMPORTANT: stop other /tl_driver stacks before running this."

_driver_override="${PXREA_RUNTIME_DIR}/tl_pxrea_driver_params.yaml"
cat > "${_driver_override}" <<EOF
tl_driver:
  ros__parameters:
    arm_ip: "${PXREA_ARM_IP}"
    arm_port: "${PXREA_ARM_PORT}"
    arm_port_aux: "${PXREA_ARM_PORT_AUX}"
EOF
echo "[pxrea native] driver override params=${_driver_override}"

if [[ "${PXREA_START_SERVICE}" == "1" ]]; then
  if [[ ! -x "${PXREA_SERVICE_DIR}/runService.sh" ]]; then
    echo "Missing executable ${PXREA_SERVICE_DIR}/runService.sh" >&2
    exit 1
  fi
  (
    cd "${PXREA_SERVICE_DIR}"
    exec ./runService.sh
  ) &
  sleep 2
fi

(
  _ros_env
  exec ros2 run tl_driver tl_driver_node \
    --ros-args \
    --params-file "${_arm_config}" \
    --params-file "${_driver_override}"
) &
_driver_pid="$!"

echo "[pxrea native] Waiting for tl_driver /tcp_pose, timeout=${PXREA_DRIVER_READY_TIMEOUT_SEC}s"
if ! kill -0 "${_driver_pid}" 2>/dev/null; then
  echo "[pxrea native] tl_driver exited during startup; see the error above." >&2
  wait "${_driver_pid}" 2>/dev/null || true
  exit 1
fi
if ! (
  _ros_env
  exec timeout "${PXREA_DRIVER_READY_TIMEOUT_SEC}" ros2 topic echo --once /tcp_pose
) >/dev/null; then
  echo "[pxrea native] timed out waiting for /tcp_pose; tl_driver is not ready." >&2
  exit 1
fi
echo "[pxrea native] tl_driver is publishing /tcp_pose; starting tl_teleop"

(
  _ros_env
  exec ros2 run tl_teleop tl_teleop \
    --ros-args \
    --params-file "${PXREA_TELEOP_CONFIG}" \
    -p pos_scale:="${PXREA_POS_SCALE}" \
    -p pos_deadzone:="${PXREA_POS_DEADZONE}" \
    -p max_pos_delta_mm:="${PXREA_MAX_POS_DELTA_MM}" \
    -p servo_speed:="${PXREA_SERVO_SPEED}"
) &

wait
