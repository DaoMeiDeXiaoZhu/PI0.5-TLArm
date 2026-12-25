#!/usr/bin/env bash
# TLIBOT TCB705 dual-arm isomorphic teleop stack using the ROS tl_driver backend.
#
# This is a separate entrypoint from start_tlibot_tcb705_dual_vr_direct_sdk.sh.
# Do not run the direct-SDK VR stack at the same time.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LZ_ROOT="${LZ_ROOT:-/home/ubuntu/lz}"
ROS_DISTRO="${SPACEMOUSE_ROS_DISTRO:-jazzy}"
DRIVER_WS="${TLIBOT_DRIVER_WS:-${LZ_ROOT}/tlibot_tcb705_driver_ws}"
ISOMORPHIC_ROOT="${ISOMORPHIC_ROOT:-${LZ_ROOT}/tcb_isomorphic_teleop}"
UMI_ROOT="${UMI_ROOT:-${LZ_ROOT}/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi}"
TL_KIN="${REPO_ROOT}/tl_kinematics"
CONDA_ENV="${ISOMORPHIC_CONDA_ENV:-tl_lerobot}"

ISOMORPHIC_START_DRIVER="${ISOMORPHIC_START_DRIVER:-1}"
ISOMORPHIC_DRIVER_READY_TIMEOUT_SEC="${ISOMORPHIC_DRIVER_READY_TIMEOUT_SEC:-60}"
ISOMORPHIC_POWER_ON="${ISOMORPHIC_POWER_ON:-1}"
ISOMORPHIC_LEFT_PORT="${ISOMORPHIC_LEFT_PORT:-/dev/ttyUSB0}"
ISOMORPHIC_RIGHT_PORT="${ISOMORPHIC_RIGHT_PORT:-/dev/ttyUSB1}"
ISOMORPHIC_BAUDRATE="${ISOMORPHIC_BAUDRATE:-115200}"
ISOMORPHIC_TARGET_FREQ="${ISOMORPHIC_TARGET_FREQ:-30.0}"
ISOMORPHIC_ANGLE_CHANGE_THRESHOLD_RAD="${ISOMORPHIC_ANGLE_CHANGE_THRESHOLD_RAD:-0.001}"
ISOMORPHIC_FK_PUBLISH_HZ="${ISOMORPHIC_FK_PUBLISH_HZ:-30.0}"
ISOMORPHIC_GRIPPER_CLOSE_THRESHOLD="${ISOMORPHIC_GRIPPER_CLOSE_THRESHOLD:-500.0}"
ISOMORPHIC_TRAJECTORY_MAX_HZ="${ISOMORPHIC_TRAJECTORY_MAX_HZ:-50.0}"
ISOMORPHIC_RESET_DURATION_SEC="${ISOMORPHIC_RESET_DURATION_SEC:-5.0}"
ISOMORPHIC_RESET_HZ="${ISOMORPHIC_RESET_HZ:-100.0}"
ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros-log}"
export ROS_LOG_DIR
mkdir -p "${ROS_LOG_DIR}"

_cleanup_jobs() {
  local p
  for p in $(jobs -p 2>/dev/null || true); do
    kill "$p" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap _cleanup_jobs INT TERM EXIT

_ros_setup="/opt/ros/${ROS_DISTRO}/setup.bash"
_spacemouse_setup="${REPO_ROOT}/.install/setup.bash"
_driver_setup="${DRIVER_WS}/install/setup.bash"

if [[ ! -f "${_ros_setup}" ]]; then
  echo "Missing ${_ros_setup}; set SPACEMOUSE_ROS_DISTRO if needed." >&2
  exit 1
fi
if [[ ! -f "${_spacemouse_setup}" ]]; then
  echo "Missing ${_spacemouse_setup}; build spacemouse_ros2 first." >&2
  exit 1
fi
if [[ ! -f "${_driver_setup}" ]]; then
  echo "Missing ${_driver_setup}; build ${DRIVER_WS} first." >&2
  exit 1
fi
if [[ ! -f "${ISOMORPHIC_ROOT}/tcb_isomorphic_teleop/tcb_isomorphic_teleop.py" ]]; then
  echo "Missing isomorphic teleop source under ${ISOMORPHIC_ROOT}" >&2
  exit 1
fi
if [[ ! -f "${UMI_ROOT}/isomorphic_tl_driver_fk_state_publisher.py" ]]; then
  echo "Missing FK capture publisher under ${UMI_ROOT}" >&2
  exit 1
fi

conda_sh=""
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
if [[ -z "${conda_sh}" ]]; then
  echo "Missing conda.sh; set CONDA_SH=/absolute/path/to/conda.sh" >&2
  exit 1
fi

_source_setup() {
  set +u
  # shellcheck source=/dev/null
  source "$1"
  set -u
}

_ros_env() {
  _source_setup "${_ros_setup}"
  _source_setup "${_spacemouse_setup}"
  _source_setup "${_driver_setup}"
}

_py_env() {
  # shellcheck source=/dev/null
  source "${conda_sh}"
  conda activate "${CONDA_ENV}"
  _ros_env
  export PYTHONPATH="${LZ_ROOT}:${TL_KIN}:${PYTHONPATH:-}"
}

_topic_ready() {
  local topic="$1"
  (
    _ros_env
    ros2 topic list 2>/dev/null | grep -Fxq "${topic}"
  ) >/dev/null 2>&1
}

_wait_for_topic() {
  local topic="$1"
  local timeout_sec="$2"
  local deadline=$((SECONDS + timeout_sec))

  while (( SECONDS < deadline )); do
    if _topic_ready "${topic}"; then
      return 0
    fi
    sleep 0.5
  done

  _topic_ready "${topic}"
}

_print_driver_topics() {
  (
    _ros_env
    ros2 topic list 2>/dev/null | grep -E '^/(tl_driver|teleop|isomorphic_capture|tl_control)' || true
  ) >&2
}

echo "[isomorphic] TLIBOT TCB705 dual-arm isomorphic teleop stack"
echo "[isomorphic] Do not run start_tlibot_tcb705_dual_vr_direct_sdk.sh at the same time."
echo "[isomorphic] master ports: left=${ISOMORPHIC_LEFT_PORT}, right=${ISOMORPHIC_RIGHT_PORT}, baud=${ISOMORPHIC_BAUDRATE}"
echo "[isomorphic] driver_ws=${DRIVER_WS}"
echo "[isomorphic] fk_publish_hz=${ISOMORPHIC_FK_PUBLISH_HZ}"
echo "[isomorphic] reset_home=${ISOMORPHIC_RESET_DURATION_SEC}s @ ${ISOMORPHIC_RESET_HZ}Hz"

if _topic_ready /tl_driver/current_joint_states; then
  echo "[isomorphic] Reusing existing /tl_driver/current_joint_states"
elif [[ "${ISOMORPHIC_START_DRIVER}" == "1" ]]; then
  echo "[isomorphic] Starting tl_driver in background"
  (
    exec "${DRIVER_WS}/start_tcb705_dual_driver.sh"
  ) &
else
  echo "[isomorphic] /tl_driver/current_joint_states is not ready and ISOMORPHIC_START_DRIVER=0" >&2
  exit 1
fi

echo "[isomorphic] Waiting for /tl_driver/current_joint_states, timeout=${ISOMORPHIC_DRIVER_READY_TIMEOUT_SEC}s"
if ! _wait_for_topic /tl_driver/current_joint_states "${ISOMORPHIC_DRIVER_READY_TIMEOUT_SEC}"; then
  echo "[isomorphic] /tl_driver/current_joint_states is not ready." >&2
  echo "[isomorphic] Visible driver/teleop topics:" >&2
  _print_driver_topics
  exit 1
fi
echo "[isomorphic] /tl_driver/current_joint_states is ready"

if [[ "${ISOMORPHIC_POWER_ON}" == "1" ]]; then
  echo "[isomorphic] Sending arm_power_on to /tl_driver/cmd"
  (
    _ros_env
    exec ros2 topic pub --once /tl_driver/cmd std_msgs/msg/String "{data: arm_power_on}"
  ) >/dev/null
fi

(
  _py_env
  cd "${ISOMORPHIC_ROOT}"
  exec python3 tcb_isomorphic_teleop/tcb_isomorphic_teleop.py \
    --ros-args \
    --params-file "${ISOMORPHIC_ROOT}/config/tcb_isomorphic_teleop.yaml" \
    -p arm_mode:=dual \
    -p left_port:="${ISOMORPHIC_LEFT_PORT}" \
    -p right_port:="${ISOMORPHIC_RIGHT_PORT}" \
    -p baudrate:="${ISOMORPHIC_BAUDRATE}" \
    -p target_freq:="${ISOMORPHIC_TARGET_FREQ}" \
    -p angle_change_threshold_rad:="${ISOMORPHIC_ANGLE_CHANGE_THRESHOLD_RAD}"
) &

(
  _py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_teleop_targets_to_driver_trajectory.py \
    --ros-args \
    -p max_publish_hz:="${ISOMORPHIC_TRAJECTORY_MAX_HZ}"
) &

(
  _py_env
  cd "${UMI_ROOT}"
  exec python3 isomorphic_tl_driver_fk_state_publisher.py \
    --joint-state-topic /tl_driver/current_joint_states \
    --left-pose-topic /isomorphic_capture/arm_pose_left \
    --right-pose-topic /isomorphic_capture/arm_pose_right \
    --publish-hz-limit "${ISOMORPHIC_FK_PUBLISH_HZ}"
) &

(
  _ros_env
  cd "${UMI_ROOT}"
  exec /usr/bin/python3 isomorphic_gripper_cmd_bridge.py \
    --close-threshold "${ISOMORPHIC_GRIPPER_CLOSE_THRESHOLD}"
) &

(
  _py_env
  cd "${UMI_ROOT}"
  exec python3 isomorphic_reset_home_bridge.py \
    --duration-sec "${ISOMORPHIC_RESET_DURATION_SEC}" \
    --publish-hz "${ISOMORPHIC_RESET_HZ}"
) &

wait
