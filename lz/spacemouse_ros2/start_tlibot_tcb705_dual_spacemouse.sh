#!/usr/bin/env bash
# TLIBOT TCB705 dual-arm cloth-folding teleop stack:
# two SpaceMouse devices -> left/right cartesian deltas -> dual-arm IK
# -> /teleop/joint_targets_left|right -> /tl_driver/joint_trajectory.
#
# Expected robot driver contract:
#   - Left arm IP:  192.0.2.14
#   - Right arm IP: 192.0.2.13
#   - Driver publishes:   /tl_driver/current_joint_states (sensor_msgs/JointState)
#   - Driver subscribes:  /tl_driver/joint_trajectory (trajectory_msgs/JointTrajectory)
#
# Default HID binding:
#   - SPACEMOUSE_HID_INDEX_LEFT=0
#   - SPACEMOUSE_HID_INDEX_RIGHT=1

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${SPACEMOUSE_ROS_DISTRO:-jazzy}"
TL_KIN="${REPO_ROOT}/tl_kinematics"
TLIBOT_LEFT_IP="${TLIBOT_LEFT_IP:-192.0.2.14}"
TLIBOT_RIGHT_IP="${TLIBOT_RIGHT_IP:-192.0.2.13}"
SPACEMOUSE_HID_INDEX_LEFT="${SPACEMOUSE_HID_INDEX_LEFT:-0}"
SPACEMOUSE_HID_INDEX_RIGHT="${SPACEMOUSE_HID_INDEX_RIGHT:-1}"
SPACEMOUSE_PUBLISH_HZ_LEFT="${SPACEMOUSE_PUBLISH_HZ_LEFT:-50.0}"
SPACEMOUSE_PUBLISH_HZ_RIGHT="${SPACEMOUSE_PUBLISH_HZ_RIGHT:-50.0}"
SPACEMOUSE_DELTA_SCALE="${SPACEMOUSE_DELTA_SCALE:-1.0}"
SPACEMOUSE_DELTA_RPY_SCALE="${SPACEMOUSE_DELTA_RPY_SCALE:-0.003}"
DUAL_IK_PUBLISH_HZ="${DUAL_IK_PUBLISH_HZ:-50.0}"
DUAL_IK_SOLVER="${DUAL_IK_SOLVER:-tracik}"
DUAL_IK_ACTIVE_TIMEOUT_SEC="${DUAL_IK_ACTIVE_TIMEOUT_SEC:-1.0}"
DUAL_IK_MAX_JOINT_STEP_DEG="${DUAL_IK_MAX_JOINT_STEP_DEG:-10.0}"
TRACIKPY_SOURCE="${TRACIKPY_SOURCE:-/home/ubuntu/lz/22.07/TCB_SDK/example/tracikpy_source}"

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

_install_setup="${REPO_ROOT}/.install/setup.bash"
if [[ ! -f "${_install_setup}" ]]; then
  echo "Missing ${_install_setup}; build first:" >&2
  echo "  cd ${REPO_ROOT} && source ${_ros_setup} && colcon build --base-paths . --symlink-install --merge-install --install-base .install" >&2
  exit 1
fi

conda_sh=""
if [[ -n "${CONDA_SH:-}" && -f "${CONDA_SH}" ]]; then
  conda_sh="${CONDA_SH}"
else
  for c in \
    "${HOME}/miniconda3/etc/profile.d/conda.sh" \
    "${HOME}/anaconda3/etc/profile.d/conda.sh" \
    "${HOME}/mambaforge/etc/profile.d/conda.sh" \
    "${HOME}/miniforge3/etc/profile.d/conda.sh"; do
    if [[ -f "${c}" ]]; then
      conda_sh="${c}"
      break
    fi
  done
fi
if [[ -z "${conda_sh}" ]]; then
  echo "Missing conda.sh; set CONDA_SH=/absolute/path/to/conda.sh" >&2
  exit 1
fi

_ros_env() {
  set +u
  # shellcheck source=/dev/null
  source "${_ros_setup}"
  # shellcheck source=/dev/null
  source "${_install_setup}"
}

_py_env() {
  # shellcheck source=/dev/null
  source "${conda_sh}"
  conda activate tl_lerobot
  _ros_env
  export TRACIKPY_SOURCE
  export PYTHONPATH="${TL_KIN}:${TRACIKPY_SOURCE}:${PYTHONPATH:-}"
}

echo "[tlibot teleop] TLIBOT TCB705 dual-arm SpaceMouse stack"
echo "[tlibot teleop] expected left_ip=${TLIBOT_LEFT_IP}, right_ip=${TLIBOT_RIGHT_IP}"
echo "[tlibot teleop] HID left=${SPACEMOUSE_HID_INDEX_LEFT}, right=${SPACEMOUSE_HID_INDEX_RIGHT}"
echo "[tlibot teleop] IK solver=${DUAL_IK_SOLVER}, max_joint_step_deg=${DUAL_IK_MAX_JOINT_STEP_DEG}"
echo "[tlibot teleop] requires existing TLIBOT driver topics: /tl_driver/current_joint_states and /tl_driver/joint_trajectory"

(
  _ros_env
  cd "${REPO_ROOT}"
  exec ros2 run spacemouse_ros2 spacemouse_node \
    --ros-args \
    -r __node:=spacemouse_left \
    -p backend:=hid \
    -p hid_device_index:="${SPACEMOUSE_HID_INDEX_LEFT}" \
    -p publish_hz:="${SPACEMOUSE_PUBLISH_HZ_LEFT}" \
    -p twist_topic:=/left/spacemouse/twist \
    -p joy_topic:=/left/spacemouse/raw \
    -p frame_id:=left_spacemouse
) &

sleep 1

(
  _ros_env
  cd "${REPO_ROOT}"
  exec ros2 run spacemouse_ros2 spacemouse_node \
    --ros-args \
    -r __node:=spacemouse_right \
    -p backend:=hid \
    -p hid_device_index:="${SPACEMOUSE_HID_INDEX_RIGHT}" \
    -p publish_hz:="${SPACEMOUSE_PUBLISH_HZ_RIGHT}" \
    -p twist_topic:=/right/spacemouse/twist \
    -p joy_topic:=/right/spacemouse/raw \
    -p frame_id:=right_spacemouse
) &

(
  _py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_spacemouse_raw_to_cartesian_delta_left.py \
    --scale "${SPACEMOUSE_DELTA_SCALE}" \
    --scale_rpy "${SPACEMOUSE_DELTA_RPY_SCALE}"
) &

(
  _py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_spacemouse_raw_to_cartesian_delta_right.py \
    --scale "${SPACEMOUSE_DELTA_SCALE}" \
    --scale_rpy "${SPACEMOUSE_DELTA_RPY_SCALE}"
) &

(
  _py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_delta_action_to_joints_ik_spacemouse_dual.py \
    --publish-hz "${DUAL_IK_PUBLISH_HZ}" \
    --ik-solver "${DUAL_IK_SOLVER}" \
    --active-timeout-sec "${DUAL_IK_ACTIVE_TIMEOUT_SEC}" \
    --ik-max-joint-step-deg "${DUAL_IK_MAX_JOINT_STEP_DEG}"
) &

(
  _py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_teleop_targets_to_driver_trajectory.py
) &

wait
