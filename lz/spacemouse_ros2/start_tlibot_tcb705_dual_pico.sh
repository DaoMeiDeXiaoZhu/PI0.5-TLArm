#!/usr/bin/env bash
# TLIBOT TCB705 dual-arm Pico teleop stack:
# Pico/XRoboToolkit controllers -> UDP absolute poses -> ROS pose topics
# -> dual-arm IK -> /teleop/joint_targets_left|right -> /tl_driver/joint_trajectory.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${SPACEMOUSE_ROS_DISTRO:-jazzy}"
TL_KIN="${REPO_ROOT}/tl_kinematics"
PICO_XROBOTKIT_ROOT="${PICO_XROBOTKIT_ROOT:-/home/ubuntu/lz/pico_/pico_fh_x86_new/src-12-11/src/changhong_pkg/XRoboToolkit-Teleop-Sample-Python}"
PICO_PYBIND_ROOT="${PICO_PYBIND_ROOT:-/home/ubuntu/lz/xrobotoolkit_ws/XRoboToolkit-Teleop-Sample-Python/dependencies/XRoboToolkit-PC-Service-Pybind}"
PICO_CONDA_ENV="${PICO_CONDA_ENV:-xrobotoolkit310}"
IK_CONDA_ENV="${IK_CONDA_ENV:-tl_lerobot}"
TRACIKPY_SOURCE="${TRACIKPY_SOURCE:-/home/ubuntu/lz/22.07/TCB_SDK/example/tracikpy_source}"
PICO_UDP_HOST="${PICO_UDP_HOST:-127.0.0.1}"
PICO_UDP_PORT="${PICO_UDP_PORT:-17061}"
PICO_PUBLISH_HZ="${PICO_PUBLISH_HZ:-100.0}"
PICO_TRANSLATION_SCALE="${PICO_TRANSLATION_SCALE:-1.0}"
PICO_ROTATION_SCALE="${PICO_ROTATION_SCALE:-0.5}"
PICO_POSE_LOWPASS_ALPHA="${PICO_POSE_LOWPASS_ALPHA:-0.25}"
PICO_ACTIVE_THRESHOLD="${PICO_ACTIVE_THRESHOLD:-0.9}"
PICO_LEFT_RESET_BUTTON="${PICO_LEFT_RESET_BUTTON:-X}"
PICO_RIGHT_RESET_BUTTON="${PICO_RIGHT_RESET_BUTTON:-A}"
DUAL_IK_PUBLISH_HZ="${DUAL_IK_PUBLISH_HZ:-100.0}"
DUAL_IK_SOLVER="${DUAL_IK_SOLVER:-tracik}"
DUAL_IK_ACTIVE_TIMEOUT_SEC="${DUAL_IK_ACTIVE_TIMEOUT_SEC:-1.0}"
DUAL_IK_MAX_JOINT_STEP_DEG="${DUAL_IK_MAX_JOINT_STEP_DEG:-10.0}"
PICO_DRIVER_TRAJECTORY_HZ="${PICO_DRIVER_TRAJECTORY_HZ:-100.0}"
PICO_DRIVER_POINT_TIME_SEC="${PICO_DRIVER_POINT_TIME_SEC:-0.01}"
PICO_DRIVER_TARGET_HOLD_SEC="${PICO_DRIVER_TARGET_HOLD_SEC:-0.05}"
PICO_SERVICE_DIR="${PICO_SERVICE_DIR:-/opt/apps/picobusinesssuite}"
PICO_START_SERVICE="${PICO_START_SERVICE:-0}"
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

if [[ ! -d "${PICO_XROBOTKIT_ROOT}" ]]; then
  echo "Missing PICO_XROBOTKIT_ROOT=${PICO_XROBOTKIT_ROOT}" >&2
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

_pico_py_env() {
  # shellcheck source=/dev/null
  source "${conda_sh}"
  conda activate "${PICO_CONDA_ENV}"
  export LD_LIBRARY_PATH="${PICO_PYBIND_ROOT}/lib:${PICO_SERVICE_DIR}/SDK/clientso/64:${PICO_SERVICE_DIR}:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="${PICO_PYBIND_ROOT}:${PICO_XROBOTKIT_ROOT}:${PYTHONPATH:-}"
}

echo "[tlibot teleop] TLIBOT TCB705 dual-arm Pico stack"
echo "[tlibot teleop] PICO_XROBOTKIT_ROOT=${PICO_XROBOTKIT_ROOT}"
echo "[tlibot teleop] PICO_CONDA_ENV=${PICO_CONDA_ENV}, IK_CONDA_ENV=${IK_CONDA_ENV}"
echo "[tlibot teleop] grip enables motion, trigger controls gripper, reset buttons left=${PICO_LEFT_RESET_BUTTON}, right=${PICO_RIGHT_RESET_BUTTON}"
echo "[tlibot teleop] Pico rate=${PICO_PUBLISH_HZ}Hz, IK rate=${DUAL_IK_PUBLISH_HZ}Hz, driver rate<=${PICO_DRIVER_TRAJECTORY_HZ}Hz"
echo "[tlibot teleop] IK solver=${DUAL_IK_SOLVER}, max_joint_step_deg=${DUAL_IK_MAX_JOINT_STEP_DEG}"
echo "[tlibot teleop] Pico scales xyz=${PICO_TRANSLATION_SCALE}, rot=${PICO_ROTATION_SCALE}, lowpass_alpha=${PICO_POSE_LOWPASS_ALPHA}"
echo "[tlibot teleop] requires existing TLIBOT driver topics: /tl_driver/current_joint_states and /tl_driver/joint_trajectory"

if [[ "${PICO_START_SERVICE}" == "1" ]]; then
  if [[ ! -x "${PICO_SERVICE_DIR}/runService.sh" ]]; then
    echo "Missing executable ${PICO_SERVICE_DIR}/runService.sh" >&2
    exit 1
  fi
  (
    cd "${PICO_SERVICE_DIR}"
    exec ./runService.sh
  ) &
  sleep 2
fi

(
  _pico_py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_pico_xr_to_udp_pose_dual.py \
    --xrobotoolkit-root "${PICO_XROBOTKIT_ROOT}" \
    --pybind-root "${PICO_PYBIND_ROOT}" \
    --udp-host "${PICO_UDP_HOST}" \
    --udp-port "${PICO_UDP_PORT}" \
    --publish-hz "${PICO_PUBLISH_HZ}" \
    --active-threshold "${PICO_ACTIVE_THRESHOLD}" \
    --left-reset-button "${PICO_LEFT_RESET_BUTTON}" \
    --right-reset-button "${PICO_RIGHT_RESET_BUTTON}"
) &

sleep 1

(
  _ik_py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_pico_udp_to_controller_pose_dual.py \
    --udp-host "${PICO_UDP_HOST}" \
    --udp-port "${PICO_UDP_PORT}"
) &

(
  _ik_py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_delta_action_to_joints_ik_spacemouse_dual.py \
    --publish-hz "${DUAL_IK_PUBLISH_HZ}" \
    --ik-solver "${DUAL_IK_SOLVER}" \
    --active-timeout-sec "${DUAL_IK_ACTIVE_TIMEOUT_SEC}" \
    --rotation-delta-mode rotvec \
    --vr-translation-scale "${PICO_TRANSLATION_SCALE}" \
    --vr-rotation-scale "${PICO_ROTATION_SCALE}" \
    --vr-pose-lowpass-alpha "${PICO_POSE_LOWPASS_ALPHA}" \
    --ik-max-joint-step-deg "${DUAL_IK_MAX_JOINT_STEP_DEG}"
) &

(
  _ik_py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_teleop_targets_to_driver_trajectory.py \
    --ros-args \
    -p point_time_from_start_sec:="${PICO_DRIVER_POINT_TIME_SEC}" \
    -p target_hold_sec:="${PICO_DRIVER_TARGET_HOLD_SEC}" \
    -p max_publish_hz:="${PICO_DRIVER_TRAJECTORY_HZ}"
) &

wait
