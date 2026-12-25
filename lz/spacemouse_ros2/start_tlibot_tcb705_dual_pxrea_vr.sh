#!/usr/bin/env bash
# TLIBOT TCB705 dual-arm PXREA VR teleop stack:
# colleague tl_teleop PXREA SDK -> /left|right/rollout/vr_controller_pose_raw
# -> dual-arm IK -> /teleop/joint_targets_left|right -> /tl_driver/joint_trajectory.
#
# This keeps the old SpaceMouse and Pico entries untouched.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${SPACEMOUSE_ROS_DISTRO:-jazzy}"
TL_KIN="${REPO_ROOT}/tl_kinematics"
TL_ASCII_WS="${TL_ASCII_WS:-/home/ubuntu/lz/tl_robot_ros2_ascii}"
TL_TELEOP_WS="${TL_TELEOP_WS:-/home/ubuntu/lz/tl_robot_ros2_cpp_tl_teleop}"
IK_CONDA_ENV="${IK_CONDA_ENV:-tl_lerobot}"
TRACIKPY_SOURCE="${TRACIKPY_SOURCE:-/home/ubuntu/lz/22.07/TCB_SDK/example/tracikpy_source}"
PXREA_PUBLISH_HZ="${PXREA_PUBLISH_HZ:-100.0}"
PXREA_ACTIVE_THRESHOLD="${PXREA_ACTIVE_THRESHOLD:-0.9}"
PXREA_SMOOTHING_ALPHA="${PXREA_SMOOTHING_ALPHA:-0.35}"
PXREA_GRIPPER_FIELD="${PXREA_GRIPPER_FIELD:-trigger}"
PXREA_LEFT_RESET_BUTTON_FIELD="${PXREA_LEFT_RESET_BUTTON_FIELD:-primaryButton}"
PXREA_RIGHT_RESET_BUTTON_FIELD="${PXREA_RIGHT_RESET_BUTTON_FIELD:-primaryButton}"
PXREA_SERVICE_DIR="${PXREA_SERVICE_DIR:-/opt/apps/roboticsservice}"
PXREA_START_SERVICE="${PXREA_START_SERVICE:-0}"
PXREA_CONFIG="${PXREA_CONFIG:-${TL_TELEOP_WS}/install/tl_teleop/share/tl_teleop/config/tl_teleop_tcb705_pose_bridge.yaml}"
DUAL_IK_PUBLISH_HZ="${DUAL_IK_PUBLISH_HZ:-100.0}"
DUAL_IK_SOLVER="${DUAL_IK_SOLVER:-tracik}"
DUAL_IK_ACTIVE_TIMEOUT_SEC="${DUAL_IK_ACTIVE_TIMEOUT_SEC:-1.0}"
DUAL_IK_MAX_JOINT_STEP_DEG="${DUAL_IK_MAX_JOINT_STEP_DEG:-10.0}"
PXREA_TRANSLATION_SCALE="${PXREA_TRANSLATION_SCALE:-1.0}"
PXREA_ROTATION_SCALE="${PXREA_ROTATION_SCALE:-0.5}"
PXREA_POSE_LOWPASS_ALPHA="${PXREA_POSE_LOWPASS_ALPHA:-0.25}"
PXREA_DRIVER_TRAJECTORY_HZ="${PXREA_DRIVER_TRAJECTORY_HZ:-100.0}"
PXREA_DRIVER_POINT_TIME_SEC="${PXREA_DRIVER_POINT_TIME_SEC:-0.01}"
PXREA_DRIVER_TARGET_HOLD_SEC="${PXREA_DRIVER_TARGET_HOLD_SEC:-0.05}"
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
if [[ ! -f "${_ros_setup}" ]]; then
  echo "Missing ${_ros_setup}; set SPACEMOUSE_ROS_DISTRO if needed." >&2
  exit 1
fi

_spacemouse_install_setup="${REPO_ROOT}/.install/setup.bash"
if [[ ! -f "${_spacemouse_install_setup}" ]]; then
  echo "Missing ${_spacemouse_install_setup}; build spacemouse_ros2 first:" >&2
  echo "  cd ${REPO_ROOT} && source ${_ros_setup} && colcon build --base-paths . --symlink-install --merge-install --install-base .install" >&2
  exit 1
fi

_tl_ascii_setup="${TL_ASCII_WS}/install/setup.bash"
if [[ ! -f "${_tl_ascii_setup}" ]]; then
  echo "Missing ${_tl_ascii_setup}; set TL_ASCII_WS if tl_ros2_interface lives elsewhere." >&2
  exit 1
fi

_tl_teleop_setup="${TL_TELEOP_WS}/install/setup.bash"
if [[ ! -f "${_tl_teleop_setup}" ]]; then
  echo "Missing ${_tl_teleop_setup}; build tl_teleop first:" >&2
  echo "  cd ${TL_TELEOP_WS} && source ${_ros_setup} && source ${_tl_ascii_setup} && colcon build --packages-select tl_teleop --symlink-install" >&2
  exit 1
fi

if [[ ! -f "${PXREA_CONFIG}" ]]; then
  echo "Missing PXREA_CONFIG=${PXREA_CONFIG}" >&2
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
  source "${_tl_ascii_setup}"
  # shellcheck source=/dev/null
  source "${_tl_teleop_setup}"
  # shellcheck source=/dev/null
  source "${_spacemouse_install_setup}"
}

_ik_py_env() {
  # shellcheck source=/dev/null
  source "${conda_sh}"
  conda activate "${IK_CONDA_ENV}"
  _ros_env
  export TRACIKPY_SOURCE
  export PYTHONPATH="${TL_KIN}:${TRACIKPY_SOURCE}:${PYTHONPATH:-}"
}

echo "[tlibot teleop] TLIBOT TCB705 dual-arm PXREA VR stack"
echo "[tlibot teleop] TL_TELEOP_WS=${TL_TELEOP_WS}"
echo "[tlibot teleop] PXREA bridge rate=${PXREA_PUBLISH_HZ}Hz, smoothing_alpha=${PXREA_SMOOTHING_ALPHA}"
echo "[tlibot teleop] IK rate=${DUAL_IK_PUBLISH_HZ}Hz, driver rate<=${PXREA_DRIVER_TRAJECTORY_HZ}Hz"
echo "[tlibot teleop] IK solver=${DUAL_IK_SOLVER}, max_joint_step_deg=${DUAL_IK_MAX_JOINT_STEP_DEG}"
echo "[tlibot teleop] PXREA scales xyz=${PXREA_TRANSLATION_SCALE}, rot=${PXREA_ROTATION_SCALE}, ik_lowpass_alpha=${PXREA_POSE_LOWPASS_ALPHA}"
echo "[tlibot teleop] requires existing TLIBOT driver topics: /tl_driver/current_joint_states and /tl_driver/joint_trajectory"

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
  exec ros2 run tl_teleop tl_teleop_tcb705_pose_bridge \
    --ros-args \
    --params-file "${PXREA_CONFIG}" \
    -p publish_hz:="${PXREA_PUBLISH_HZ}" \
    -p active_threshold:="${PXREA_ACTIVE_THRESHOLD}" \
    -p smoothing_alpha:="${PXREA_SMOOTHING_ALPHA}" \
    -p gripper_field:="${PXREA_GRIPPER_FIELD}" \
    -p left_reset_button_field:="${PXREA_LEFT_RESET_BUTTON_FIELD}" \
    -p right_reset_button_field:="${PXREA_RIGHT_RESET_BUTTON_FIELD}"
) &

sleep 1

(
  _ik_py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_delta_action_to_joints_ik_spacemouse_dual.py \
    --publish-hz "${DUAL_IK_PUBLISH_HZ}" \
    --ik-solver "${DUAL_IK_SOLVER}" \
    --active-timeout-sec "${DUAL_IK_ACTIVE_TIMEOUT_SEC}" \
    --rotation-delta-mode rotvec \
    --vr-translation-scale "${PXREA_TRANSLATION_SCALE}" \
    --vr-rotation-scale "${PXREA_ROTATION_SCALE}" \
    --vr-pose-lowpass-alpha "${PXREA_POSE_LOWPASS_ALPHA}" \
    --ik-max-joint-step-deg "${DUAL_IK_MAX_JOINT_STEP_DEG}"
) &

(
  _ik_py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_teleop_targets_to_driver_trajectory.py \
    --ros-args \
    -p point_time_from_start_sec:="${PXREA_DRIVER_POINT_TIME_SEC}" \
    -p target_hold_sec:="${PXREA_DRIVER_TARGET_HOLD_SEC}" \
    -p max_publish_hz:="${PXREA_DRIVER_TRAJECTORY_HZ}"
) &

wait
