#!/usr/bin/env bash
# TLIBOT TCB705 dual-arm VR stack using the ROS tl_driver backend.
#
# This keeps the direct-SDK version untouched. It reuses the existing VR ->
# dual IK chain, but sends the final 14-joint command through:
#   /teleop/joint_targets_left|right -> /tl_driver/joint_trajectory
#
# Start /home/ubuntu/lz/tlibot_tcb705_driver_ws/start_tcb705_dual_driver.sh
# before this script. Do not run the direct-SDK VR stack at the same time.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${SPACEMOUSE_ROS_DISTRO:-jazzy}"
VR_DRIVER_READY_TIMEOUT_SEC="${VR_DRIVER_READY_TIMEOUT_SEC:-15}"
VR_DRIVER_POWER_ON="${VR_DRIVER_POWER_ON:-1}"
ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros-log}"
export ROS_LOG_DIR
mkdir -p "${ROS_LOG_DIR}"

_ros_setup="/opt/ros/${ROS_DISTRO}/setup.bash"
_install_setup="${REPO_ROOT}/.install/setup.bash"

if [[ ! -f "${_ros_setup}" ]]; then
  echo "Missing ${_ros_setup}; set SPACEMOUSE_ROS_DISTRO if needed." >&2
  exit 1
fi
if [[ ! -f "${_install_setup}" ]]; then
  echo "Missing ${_install_setup}; build first:" >&2
  echo "  cd ${REPO_ROOT} && source ${_ros_setup} && colcon build --base-paths . --symlink-install --merge-install --install-base .install" >&2
  exit 1
fi

_ros_env() {
  set +u
  # shellcheck source=/dev/null
  source "${_ros_setup}"
  # shellcheck source=/dev/null
  source "${_install_setup}"
}

echo "[driver-backend vr] TLIBOT TCB705 dual-arm VR driver-backend stack"
echo "[driver-backend vr] This uses /tl_driver/joint_trajectory, not direct SDK servoJ."
echo "[driver-backend vr] Stop start_tlibot_tcb705_dual_vr_direct_sdk.sh before using this."
echo "[driver-backend vr] Waiting for /tl_driver/current_joint_states, timeout=${VR_DRIVER_READY_TIMEOUT_SEC}s"

if ! (
  _ros_env
  exec timeout "${VR_DRIVER_READY_TIMEOUT_SEC}" ros2 topic echo --once /tl_driver/current_joint_states
) >/dev/null; then
  cat >&2 <<EOF
[driver-backend vr] /tl_driver/current_joint_states is not ready.
Start the dual-arm driver first:
  cd /home/ubuntu/lz/tlibot_tcb705_driver_ws
  ./start_tcb705_dual_driver.sh
EOF
  exit 1
fi

if ! (
  _ros_env
  exec timeout 3 ros2 topic info /tl_driver/joint_trajectory
) >/dev/null; then
  echo "[driver-backend vr] /tl_driver/joint_trajectory is not visible; check the driver stack." >&2
  exit 1
fi

if [[ "${VR_DRIVER_POWER_ON}" == "1" ]]; then
  echo "[driver-backend vr] Sending arm_power_on to /tl_driver/cmd"
  (
    _ros_env
    exec ros2 topic pub --once /tl_driver/cmd std_msgs/msg/String "{data: arm_power_on}"
  ) >/dev/null
else
  echo "[driver-backend vr] VR_DRIVER_POWER_ON=0, not sending arm_power_on"
fi

echo "[driver-backend vr] Starting existing VR -> IK -> /tl_driver/joint_trajectory chain"
exec "${REPO_ROOT}/start_tlibot_tcb705_dual_vr.sh"
