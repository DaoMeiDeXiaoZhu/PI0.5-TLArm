#!/usr/bin/env bash
# TLIBOT TCB705 dual-arm VR direct-SDK teleop stack:
# XRoboToolkit controllers -> UDP absolute poses -> /left|right/rollout/vr_controller_pose_raw
# -> 22.07 reference RobotKinematics -> 22.07 reference nrc_interface servoJ.
#
# IMPORTANT: do not run tl_driver at the same time. This stack opens the same
# robot 6001/7000 SDK ports directly.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${SPACEMOUSE_ROS_DISTRO:-jazzy}"
TL_KIN="${REPO_ROOT}/tl_kinematics"
XROBOTKIT_ROOT="${XROBOTKIT_ROOT:-/home/ubuntu/lz/xrobotoolkit_ws/XRoboToolkit-Teleop-Sample-Python}"
VR_CONDA_ENV="${VR_CONDA_ENV:-xrobotoolkit310}"
IK_CONDA_ENV="${IK_CONDA_ENV:-tl_lerobot}"
TL_REFERENCE_SDK_ROOT="${TL_REFERENCE_SDK_ROOT:-/home/ubuntu/lz/22.07/TCB_SDK}"
TL_REFERENCE_SDK_EXAMPLE="${TL_REFERENCE_SDK_EXAMPLE:-${TL_REFERENCE_SDK_ROOT}/example}"
TL_REFERENCE_IK_FILE="${TL_REFERENCE_IK_FILE:-/home/ubuntu/lz/tl_kinematics/tl_kinematics.py}"
TL_REFERENCE_NRC_SDK_DIR="${TL_REFERENCE_NRC_SDK_DIR:-${TL_REFERENCE_SDK_EXAMPLE}/天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86}"
TL_REFERENCE_SDK_PYTHON="${TL_REFERENCE_SDK_PYTHON:-/home/ubuntu/miniconda3/envs/xrobotoolkit310/bin/python}"
VR_UDP_HOST="${VR_UDP_HOST:-127.0.0.1}"
VR_UDP_PORT="${VR_UDP_PORT:-17051}"
VR_PUBLISH_HZ="${VR_PUBLISH_HZ:-100.0}"
VR_ACTIVE_THRESHOLD="${VR_ACTIVE_THRESHOLD:-0.9}"
VR_LEFT_RESET_BUTTON="${VR_LEFT_RESET_BUTTON:-X}"
VR_RIGHT_RESET_BUTTON="${VR_RIGHT_RESET_BUTTON:-A}"
TLIBOT_LEFT_IP="${TLIBOT_LEFT_IP:-192.0.2.14}"
TLIBOT_RIGHT_IP="${TLIBOT_RIGHT_IP:-192.0.2.13}"
DIRECT_SDK_SPEED="${DIRECT_SDK_SPEED:-60}"
DIRECT_CONTROL_HZ="${DIRECT_CONTROL_HZ:-30.0}"
DIRECT_STATE_PUBLISH_HZ="${DIRECT_STATE_PUBLISH_HZ:-30.0}"
DIRECT_IK_RETRIES="${DIRECT_IK_RETRIES:-0}"
DIRECT_IK_MAX_DELTA_DEG="${DIRECT_IK_MAX_DELTA_DEG:-8.0}"
TL_IK_DLS_LAMBDA="${TL_IK_DLS_LAMBDA:-0.05}"
TL_IK_DLS_MAX_LAMBDA="${TL_IK_DLS_MAX_LAMBDA:-0.15}"
TL_IK_SINGULAR_SIGMA_THRESH="${TL_IK_SINGULAR_SIGMA_THRESH:-0.04}"
TL_IK_NULLSPACE_GAIN="${TL_IK_NULLSPACE_GAIN:-0.005}"
TL_IK_LIMIT_AVOID_GAIN="${TL_IK_LIMIT_AVOID_GAIN:-0.03}"
TL_IK_LIMIT_MARGIN_DEG="${TL_IK_LIMIT_MARGIN_DEG:-20.0}"
TL_IK_MAX_ITER_STEP_DEG="${TL_IK_MAX_ITER_STEP_DEG:-6.0}"
DIRECT_ACTIVE_RELEASE_GRACE_SEC="${DIRECT_ACTIVE_RELEASE_GRACE_SEC:-0.25}"
DIRECT_VR_TRANSLATION_SCALE="${DIRECT_VR_TRANSLATION_SCALE:-1.0}"
DIRECT_VR_ROTATION_SCALE="${DIRECT_VR_ROTATION_SCALE:-0.5}"
DIRECT_VR_POSE_LOWPASS_ALPHA="${DIRECT_VR_POSE_LOWPASS_ALPHA:-0.45}"
DIRECT_VR_SPLINE_ENABLED="${DIRECT_VR_SPLINE_ENABLED:-0}"
DIRECT_VR_SPLINE_HORIZON_SAMPLES="${DIRECT_VR_SPLINE_HORIZON_SAMPLES:-1.5}"
DIRECT_VR_TARGET_MAX_STEP_M="${DIRECT_VR_TARGET_MAX_STEP_M:-0.015}"
DIRECT_VR_TARGET_MAX_ROT_STEP_RAD="${DIRECT_VR_TARGET_MAX_ROT_STEP_RAD:-0.10}"
DIRECT_VR_JOINT_MAX_STEP_DEG="${DIRECT_VR_JOINT_MAX_STEP_DEG:-5.0}"
DIRECT_ABSOLUTE_POSE_MAX_STEP_M="${DIRECT_ABSOLUTE_POSE_MAX_STEP_M:-0.005}"
DIRECT_ABSOLUTE_POSE_MAX_ROT_STEP_RAD="${DIRECT_ABSOLUTE_POSE_MAX_ROT_STEP_RAD:-0.02}"
DIRECT_ABSOLUTE_JOINT_MAX_STEP_DEG="${DIRECT_ABSOLUTE_JOINT_MAX_STEP_DEG:-3.0}"
DIRECT_RESET_DURATION_SEC="${DIRECT_RESET_DURATION_SEC:-5.0}"
DIRECT_RESET_HZ="${DIRECT_RESET_HZ:-100.0}"
DIRECT_REPLAY_INPUT_ONLY="${DIRECT_REPLAY_INPUT_ONLY:-0}"
DIRECT_ENABLE_REPLAY_INPUTS="${DIRECT_ENABLE_REPLAY_INPUTS:-${DIRECT_REPLAY_INPUT_ONLY}}"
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

if [[ "${DIRECT_REPLAY_INPUT_ONLY}" != "1" && ! -d "${XROBOTKIT_ROOT}" ]]; then
  echo "Missing XROBOTKIT_ROOT=${XROBOTKIT_ROOT}" >&2
  exit 1
fi
if [[ ! -f "${TL_REFERENCE_IK_FILE}" ]]; then
  echo "Missing TL_REFERENCE_IK_FILE=${TL_REFERENCE_IK_FILE}" >&2
  exit 1
fi
if [[ ! -d "${TL_REFERENCE_NRC_SDK_DIR}" ]]; then
  echo "Missing TL_REFERENCE_NRC_SDK_DIR=${TL_REFERENCE_NRC_SDK_DIR}" >&2
  exit 1
fi
if [[ ! -x "${TL_REFERENCE_SDK_PYTHON}" ]]; then
  echo "Missing executable TL_REFERENCE_SDK_PYTHON=${TL_REFERENCE_SDK_PYTHON}" >&2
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
  export DIRECT_IK_MAX_DELTA_DEG
  export TL_IK_DLS_LAMBDA TL_IK_DLS_MAX_LAMBDA TL_IK_SINGULAR_SIGMA_THRESH
  export TL_IK_NULLSPACE_GAIN TL_IK_LIMIT_AVOID_GAIN TL_IK_LIMIT_MARGIN_DEG TL_IK_MAX_ITER_STEP_DEG
  export PYTHONPATH="${TL_KIN}:${TL_REFERENCE_SDK_ROOT}:${TL_REFERENCE_SDK_ROOT}/utils:${PYTHONPATH:-}"
}

_vr_py_env() {
  # shellcheck source=/dev/null
  source "${conda_sh}"
  conda activate "${VR_CONDA_ENV}"
  export PYTHONPATH="${XROBOTKIT_ROOT}:${XROBOTKIT_ROOT}/dependencies/XRoboToolkit-PC-Service-Pybind:${PYTHONPATH:-}"
}

echo "[direct-sdk vr] TLIBOT TCB705 dual-arm VR direct SDK stack"
echo "[direct-sdk vr] IMPORTANT: stop tl_driver before running this stack."
echo "[direct-sdk vr] left_ip=${TLIBOT_LEFT_IP}, right_ip=${TLIBOT_RIGHT_IP}"
echo "[direct-sdk vr] reference IK=${TL_REFERENCE_IK_FILE}"
echo "[direct-sdk vr] state_publish_hz=${DIRECT_STATE_PUBLISH_HZ}"
echo "[direct-sdk vr] ik_retries=${DIRECT_IK_RETRIES}"
echo "[direct-sdk vr] ik_max_delta_deg=${DIRECT_IK_MAX_DELTA_DEG}"
echo "[direct-sdk vr] ik_dls_lambda=${TL_IK_DLS_LAMBDA}, ik_dls_max_lambda=${TL_IK_DLS_MAX_LAMBDA}, singular_sigma_thresh=${TL_IK_SINGULAR_SIGMA_THRESH}"
echo "[direct-sdk vr] nullspace_gain=${TL_IK_NULLSPACE_GAIN}, limit_avoid_gain=${TL_IK_LIMIT_AVOID_GAIN}, limit_margin_deg=${TL_IK_LIMIT_MARGIN_DEG}, max_iter_step_deg=${TL_IK_MAX_ITER_STEP_DEG}"
echo "[direct-sdk vr] active_release_grace_sec=${DIRECT_ACTIVE_RELEASE_GRACE_SEC}"
echo "[direct-sdk vr] reference SDK=${TL_REFERENCE_NRC_SDK_DIR}"
echo "[direct-sdk vr] SDK python=${TL_REFERENCE_SDK_PYTHON}"
echo "[direct-sdk vr] VR rate=${VR_PUBLISH_HZ}Hz"
echo "[direct-sdk vr] servoJ uses reference vmax=60, amax=3000, jmax=50000"
echo "[direct-sdk vr] legacy VR mapping scale=${DIRECT_VR_TRANSLATION_SCALE}, rot_scale=${DIRECT_VR_ROTATION_SCALE}, lowpass=${DIRECT_VR_POSE_LOWPASS_ALPHA}"
echo "[direct-sdk vr] cubic spline enabled=${DIRECT_VR_SPLINE_ENABLED}, current_to_target_horizon=${DIRECT_VR_SPLINE_HORIZON_SAMPLES} samples"
echo "[direct-sdk vr] VR target limit max_step=${DIRECT_VR_TARGET_MAX_STEP_M}m, max_rot=${DIRECT_VR_TARGET_MAX_ROT_STEP_RAD}rad, joint_max_step=${DIRECT_VR_JOINT_MAX_STEP_DEG}deg"
echo "[direct-sdk vr] absolute replay max_step=${DIRECT_ABSOLUTE_POSE_MAX_STEP_M}m, max_rot=${DIRECT_ABSOLUTE_POSE_MAX_ROT_STEP_RAD}rad"
echo "[direct-sdk vr] absolute joint replay max_step=${DIRECT_ABSOLUTE_JOINT_MAX_STEP_DEG}deg"
echo "[direct-sdk vr] reset=${DIRECT_RESET_DURATION_SEC}s @ ${DIRECT_RESET_HZ}Hz"
echo "[direct-sdk vr] replay_input_only=${DIRECT_REPLAY_INPUT_ONLY}"
echo "[direct-sdk vr] enable_replay_inputs=${DIRECT_ENABLE_REPLAY_INPUTS}"

replay_input_args=()
if [[ "${DIRECT_ENABLE_REPLAY_INPUTS}" == "1" ]]; then
  replay_input_args=(--enable-replay-inputs)
fi
spline_args=()
if [[ "${DIRECT_VR_SPLINE_ENABLED}" == "1" ]]; then
  spline_args=(--vr-spline-enabled)
fi

if [[ "${DIRECT_REPLAY_INPUT_ONLY}" != "1" ]]; then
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
else
  echo "[direct-sdk vr] replay mode: external publisher must provide /left|right/rollout/vr_controller_pose_raw"
fi

(
  _ik_py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_vr_direct_sdk_teleop_dual.py \
    --left-ip "${TLIBOT_LEFT_IP}" \
    --right-ip "${TLIBOT_RIGHT_IP}" \
    --reference-ik-file "${TL_REFERENCE_IK_FILE}" \
    --reference-sdk-dir "${TL_REFERENCE_NRC_SDK_DIR}" \
    --sdk-python "${TL_REFERENCE_SDK_PYTHON}" \
    --speed "${DIRECT_SDK_SPEED}" \
    --control-hz "${DIRECT_CONTROL_HZ}" \
    --state-publish-hz "${DIRECT_STATE_PUBLISH_HZ}" \
    --ik-retries "${DIRECT_IK_RETRIES}" \
    --active-release-grace-sec "${DIRECT_ACTIVE_RELEASE_GRACE_SEC}" \
    "${replay_input_args[@]}" \
    --vr-translation-scale "${DIRECT_VR_TRANSLATION_SCALE}" \
    --vr-rotation-scale "${DIRECT_VR_ROTATION_SCALE}" \
    --vr-pose-lowpass-alpha "${DIRECT_VR_POSE_LOWPASS_ALPHA}" \
    "${spline_args[@]}" \
    --vr-spline-horizon-samples "${DIRECT_VR_SPLINE_HORIZON_SAMPLES}" \
    --vr-target-max-step-m "${DIRECT_VR_TARGET_MAX_STEP_M}" \
    --vr-target-max-rot-step-rad "${DIRECT_VR_TARGET_MAX_ROT_STEP_RAD}" \
    --vr-joint-max-step-deg "${DIRECT_VR_JOINT_MAX_STEP_DEG}" \
    --absolute-pose-max-step-m "${DIRECT_ABSOLUTE_POSE_MAX_STEP_M}" \
    --absolute-pose-max-rot-step-rad "${DIRECT_ABSOLUTE_POSE_MAX_ROT_STEP_RAD}" \
    --absolute-joint-max-step-deg "${DIRECT_ABSOLUTE_JOINT_MAX_STEP_DEG}" \
    --reset-duration-sec "${DIRECT_RESET_DURATION_SEC}" \
    --reset-hz "${DIRECT_RESET_HZ}"
) &

wait
