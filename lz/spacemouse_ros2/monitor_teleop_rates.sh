#!/usr/bin/env bash
# Monitor VR/teleop/driver topic rates in one terminal.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${SPACEMOUSE_ROS_DISTRO:-jazzy}"
IK_CONDA_ENV="${IK_CONDA_ENV:-tl_lerobot}"
ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ros-log}"
export ROS_LOG_DIR
mkdir -p "${ROS_LOG_DIR}"

_ros_setup="/opt/ros/${ROS_DISTRO}/setup.bash"
if [[ ! -f "${_ros_setup}" ]]; then
  echo "Missing ${_ros_setup}; set SPACEMOUSE_ROS_DISTRO if needed." >&2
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

# shellcheck source=/dev/null
source "${conda_sh}"
conda activate "${IK_CONDA_ENV}"

set +u
# shellcheck source=/dev/null
source "${_ros_setup}"
if [[ -f "${REPO_ROOT}/.install/setup.bash" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/.install/setup.bash"
fi
set -u

exec python3 "${REPO_ROOT}/tools/monitor_teleop_rates.py" "$@"
