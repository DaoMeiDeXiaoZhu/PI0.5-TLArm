#!/usr/bin/env bash
# TLIBOT TCB705 dual-arm VR teleop stack:
# XRoboToolkit controllers -> UDP deltas -> ROS cartesian deltas -> dual-arm IK
# -> /teleop/joint_targets_left|right -> /tl_driver/joint_trajectory.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${SPACEMOUSE_ROS_DISTRO:-jazzy}"
TL_KIN="${REPO_ROOT}/tl_kinematics"
XROBOTKIT_ROOT="${XROBOTKIT_ROOT:-/home/ubuntu/lz/xrobotoolkit_ws/XRoboToolkit-Teleop-Sample-Python}"
VR_CONDA_ENV="${VR_CONDA_ENV:-xrobotoolkit310}"
IK_CONDA_ENV="${IK_CONDA_ENV:-tl_lerobot}"
TRACIKPY_SOURCE="${TRACIKPY_SOURCE:-/home/ubuntu/lz/22.07/TCB_SDK/example/tracikpy_source}"
VR_UDP_HOST="${VR_UDP_HOST:-127.0.0.1}"
VR_UDP_PORT="${VR_UDP_PORT:-17051}"
VR_PUBLISH_HZ="${VR_PUBLISH_HZ:-100.0}"
VR_TRANSLATION_SCALE="${VR_TRANSLATION_SCALE:-1.0}"
VR_ROTATION_SCALE="${VR_ROTATION_SCALE:-0.5}"
VR_POSE_LOWPASS_ALPHA="${VR_POSE_LOWPASS_ALPHA:-0.25}"
VR_ACTIVE_THRESHOLD="${VR_ACTIVE_THRESHOLD:-0.9}"
VR_LEFT_RESET_BUTTON="${VR_LEFT_RESET_BUTTON:-X}"
VR_RIGHT_RESET_BUTTON="${VR_RIGHT_RESET_BUTTON:-A}"
DUAL_IK_PUBLISH_HZ="${DUAL_IK_PUBLISH_HZ:-100.0}"
DUAL_IK_SOLVER="${DUAL_IK_SOLVER:-tracik}"
DUAL_IK_ACTIVE_TIMEOUT_SEC="${DUAL_IK_ACTIVE_TIMEOUT_SEC:-1.0}"
DUAL_IK_MAX_JOINT_STEP_DEG="${DUAL_IK_MAX_JOINT_STEP_DEG:-10.0}"
VR_DRIVER_TRAJECTORY_HZ="${VR_DRIVER_TRAJECTORY_HZ:-100.0}"
VR_DRIVER_POINT_TIME_SEC="${VR_DRIVER_POINT_TIME_SEC:-0.01}"
VR_DRIVER_TARGET_HOLD_SEC="${VR_DRIVER_TARGET_HOLD_SEC:-0.05}"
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

_install_setup="${REPO_ROOT}/.install/setup.bash"
if [[ ! -f "${_install_setup}" ]]; then
  echo "Missing ${_install_setup}; build first:" >&2
  echo "  cd ${REPO_ROOT} && source ${_ros_setup} && colcon build --base-paths . --symlink-install --merge-install --install-base .install" >&2
  exit 1
fi

if [[ ! -d "${XROBOTKIT_ROOT}" ]]; then
  echo "Missing XROBOTKIT_ROOT=${XROBOTKIT_ROOT}" >&2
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

_ik_py_env() {
  # shellcheck source=/dev/null
  source "${conda_sh}"
  conda activate "${IK_CONDA_ENV}"
  _ros_env
  export TRACIKPY_SOURCE
  export PYTHONPATH="${TL_KIN}:${TRACIKPY_SOURCE}:${PYTHONPATH:-}"
}

_vr_py_env() {
  # shellcheck source=/dev/null
  source "${conda_sh}"
  conda activate "${VR_CONDA_ENV}"
  export PYTHONPATH="${XROBOTKIT_ROOT}:${XROBOTKIT_ROOT}/dependencies/XRoboToolkit-PC-Service-Pybind:${PYTHONPATH:-}"
}

echo "[tlibot teleop] TLIBOT TCB705 dual-arm VR stack"
echo "[tlibot teleop] XROBOTKIT_ROOT=${XROBOTKIT_ROOT}"
echo "[tlibot teleop] VR_CONDA_ENV=${VR_CONDA_ENV}, IK_CONDA_ENV=${IK_CONDA_ENV}"
echo "[tlibot teleop] grip enables motion, trigger controls gripper, reset buttons left=${VR_LEFT_RESET_BUTTON}, right=${VR_RIGHT_RESET_BUTTON}"
echo "[tlibot teleop] VR rate=${VR_PUBLISH_HZ}Hz, IK rate=${DUAL_IK_PUBLISH_HZ}Hz, driver rate<=${VR_DRIVER_TRAJECTORY_HZ}Hz"
echo "[tlibot teleop] IK solver=${DUAL_IK_SOLVER}, max_joint_step_deg=${DUAL_IK_MAX_JOINT_STEP_DEG}"
echo "[tlibot teleop] VR direct-pico scales xyz=${VR_TRANSLATION_SCALE}, rot=${VR_ROTATION_SCALE}, lowpass_alpha=${VR_POSE_LOWPASS_ALPHA}"
echo "[tlibot teleop] requires existing TLIBOT driver topics: /tl_driver/current_joint_states and /tl_driver/joint_trajectory"

(
  _vr_py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_vr_xr_to_udp_delta_dual.py \
    --xrobotoolkit-root "${XROBOTKIT_ROOT}" \
    --udp-host "${VR_UDP_HOST}" \
    --udp-port "${VR_UDP_PORT}" \
    --publish-hz "${VR_PUBLISH_HZ}" \
    --active-threshold "${VR_ACTIVE_THRESHOLD}" \
    --left-reset-button "${VR_LEFT_RESET_BUTTON}" \
    --right-reset-button "${VR_RIGHT_RESET_BUTTON}"
) &

sleep 1

(
  _ik_py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_vr_udp_to_cartesian_delta_dual.py \
    --udp-host "${VR_UDP_HOST}" \
    --udp-port "${VR_UDP_PORT}"
) &

(
  _ik_py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_delta_action_to_joints_ik_spacemouse_dual.py \
    --publish-hz "${DUAL_IK_PUBLISH_HZ}" \
    --ik-solver "${DUAL_IK_SOLVER}" \
    --active-timeout-sec "${DUAL_IK_ACTIVE_TIMEOUT_SEC}" \
    --rotation-delta-mode rotvec \
    --vr-translation-scale "${VR_TRANSLATION_SCALE}" \
    --vr-rotation-scale "${VR_ROTATION_SCALE}" \
    --vr-pose-lowpass-alpha "${VR_POSE_LOWPASS_ALPHA}" \
    --ik-max-joint-step-deg "${DUAL_IK_MAX_JOINT_STEP_DEG}"
) &

(
  _ik_py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_teleop_targets_to_driver_trajectory.py \
    --ros-args \
    -p point_time_from_start_sec:="${VR_DRIVER_POINT_TIME_SEC}" \
    -p target_hold_sec:="${VR_DRIVER_TARGET_HOLD_SEC}" \
    -p max_publish_hz:="${VR_DRIVER_TRAJECTORY_HZ}"
) &

wait
