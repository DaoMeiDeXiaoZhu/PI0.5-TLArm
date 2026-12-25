#!/usr/bin/env bash
# Parallel cuRobo VR path for the TCB705 dual-arm direct-SDK stack.
#
# Legacy path remains:
#   start_tlibot_tcb705_dual_vr_direct_sdk.sh
#
# This launcher keeps the existing XRoboToolkit -> UDP -> ROS input bridge and
# the existing Python-3.10 NRC SDK worker, but replaces only the ROS-side IK
# worker with cuRobo.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${SPACEMOUSE_ROS_DISTRO:-jazzy}"
TL_KIN="${REPO_ROOT}/tl_kinematics"
CUROBO_ROOT="${CUROBO_ROOT:-/home/ubuntu/lz/curobo}"
XROBOTKIT_ROOT="${XROBOTKIT_ROOT:-/home/ubuntu/lz/xrobotoolkit_ws/XRoboToolkit-Teleop-Sample-Python}"
VR_CONDA_ENV="${VR_CONDA_ENV:-xrobotoolkit310}"
CUROBO_CONDA_ENV="${CUROBO_CONDA_ENV:-tl_lerobot}"
TL_REFERENCE_SDK_ROOT="${TL_REFERENCE_SDK_ROOT:-/home/ubuntu/lz/22.07/TCB_SDK}"
TL_REFERENCE_SDK_EXAMPLE="${TL_REFERENCE_SDK_EXAMPLE:-${TL_REFERENCE_SDK_ROOT}/example}"
TL_REFERENCE_NRC_SDK_DIR="${TL_REFERENCE_NRC_SDK_DIR:-${TL_REFERENCE_SDK_EXAMPLE}/天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86}"
TL_REFERENCE_SDK_PYTHON="${TL_REFERENCE_SDK_PYTHON:-/home/ubuntu/miniconda3/envs/xrobotoolkit310/bin/python}"
VR_UDP_HOST="${VR_UDP_HOST:-127.0.0.1}"
VR_UDP_PORT="${VR_UDP_PORT:-17051}"
VR_PUBLISH_HZ="${VR_PUBLISH_HZ:-90.0}"
VR_ACTIVE_THRESHOLD="${VR_ACTIVE_THRESHOLD:-0.9}"
VR_LEFT_RESET_BUTTON="${VR_LEFT_RESET_BUTTON:-X}"
VR_RIGHT_RESET_BUTTON="${VR_RIGHT_RESET_BUTTON:-A}"
TLIBOT_LEFT_IP="${TLIBOT_LEFT_IP:-192.0.2.14}"
TLIBOT_RIGHT_IP="${TLIBOT_RIGHT_IP:-192.0.2.13}"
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
_install_setup="${REPO_ROOT}/.install/setup.bash"
if [[ ! -f "${_ros_setup}" ]]; then
  echo "Missing ${_ros_setup}; set SPACEMOUSE_ROS_DISTRO if needed." >&2
  exit 1
fi
if [[ ! -f "${_install_setup}" ]]; then
  echo "Missing ${_install_setup}; build the existing spacemouse_ros2 workspace first." >&2
  exit 1
fi
if [[ ! -d "${CUROBO_ROOT}" ]]; then
  echo "Missing CUROBO_ROOT=${CUROBO_ROOT}" >&2
  exit 1
fi
if [[ ! -d "${XROBOTKIT_ROOT}" ]]; then
  echo "Missing XROBOTKIT_ROOT=${XROBOTKIT_ROOT}" >&2
  exit 1
fi
if [[ ! -d "${TL_REFERENCE_NRC_SDK_DIR}" ]]; then
  echo "Missing TL_REFERENCE_NRC_SDK_DIR=${TL_REFERENCE_NRC_SDK_DIR}" >&2
  exit 1
fi
if [[ ! -x "${TL_REFERENCE_SDK_PYTHON}" ]]; then
  echo "Missing TL_REFERENCE_SDK_PYTHON=${TL_REFERENCE_SDK_PYTHON}" >&2
  exit 1
fi

conda_sh=""
for c in \
  "${CONDA_SH:-}" \
  "${HOME}/miniconda3/etc/profile.d/conda.sh" \
  "${HOME}/anaconda3/etc/profile.d/conda.sh" \
  "${HOME}/mambaforge/etc/profile.d/conda.sh" \
  "${HOME}/miniforge3/etc/profile.d/conda.sh"; do
  if [[ -n "${c}" && -f "${c}" ]]; then
    conda_sh="${c}"
    break
  fi
done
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

_curobo_py_env() {
  # shellcheck source=/dev/null
  source "${conda_sh}"
  conda activate "${CUROBO_CONDA_ENV}"
  _ros_env
  export PYTHONPATH="${CUROBO_ROOT}:${TL_KIN}:${TL_REFERENCE_SDK_ROOT}:${TL_REFERENCE_SDK_ROOT}/utils:${PYTHONPATH:-}"
}

_vr_py_env() {
  # shellcheck source=/dev/null
  source "${conda_sh}"
  conda activate "${VR_CONDA_ENV}"
  export PYTHONPATH="${XROBOTKIT_ROOT}:${XROBOTKIT_ROOT}/dependencies/XRoboToolkit-PC-Service-Pybind:${PYTHONPATH:-}"
}

_curobo_preflight() {
  _curobo_py_env
  cd "${TL_KIN}"
  python3 -c 'import torch; import curobo; from curobo._src.types.robot import RobotCfg; assert torch.cuda.is_available(), "torch.cuda.is_available() is False"; print("[curobo vr] cuRobo import/CUDA preflight passed")'
}

_curobo_preflight

echo "[curobo vr] TLIBOT TCB705 dual-arm VR direct SDK stack"
echo "[curobo vr] OLD PATH UNCHANGED: ${REPO_ROOT}/start_tlibot_tcb705_dual_vr_direct_sdk.sh"
echo "[curobo vr] cuRobo root=${CUROBO_ROOT} env=${CUROBO_CONDA_ENV}"
echo "[curobo vr] left_ip=${TLIBOT_LEFT_IP}, right_ip=${TLIBOT_RIGHT_IP}"
echo "[curobo vr] CUDA preflight is performed before SDK connection"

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
_vr_pid=$!

sleep 1

(
  _curobo_py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_vr_udp_to_cartesian_delta_dual.py \
    --udp-host "${VR_UDP_HOST}" \
    --udp-port "${VR_UDP_PORT}"
) &
_udp_pid=$!

(
  _curobo_py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_vr_curobo_direct_sdk_teleop_dual.py \
    --left-ip "${TLIBOT_LEFT_IP}" \
    --right-ip "${TLIBOT_RIGHT_IP}" \
    --sdk-dir "${TL_REFERENCE_NRC_SDK_DIR}" \
    --sdk-python "${TL_REFERENCE_SDK_PYTHON}"
) &
_curobo_pid=$!

# Stop the whole parallel stack as soon as any critical child exits.  This is
# important when cuRobo or the SDK worker fails during initialization: the VR
# input processes must not remain alive and keep printing stale-pose warnings.
set +e
wait -n "${_vr_pid}" "${_udp_pid}" "${_curobo_pid}"
_status=$?
set -e
exit "${_status}"
