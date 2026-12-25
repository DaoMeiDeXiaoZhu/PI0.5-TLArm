#!/usr/bin/env bash
# 同时启动：TCB710 机械臂驱动 → 3Dconnexion SpaceMouse ROS 节点 → Joy 转笛卡尔增量 → 增量 + 关节状态 IK。
# 用法：在仓库根目录执行 ./start_spacemouse_teleop_stack.sh
# 环境变量：
#   SPACEMOUSE_ROS_DISTRO  默认 jazzy（与 /opt/ros/<distro> 一致）
#   CONDA_SH               若未自动找到 conda.sh，设为绝对路径，例如 .../miniconda3/etc/profile.d/conda.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_DISTRO="${SPACEMOUSE_ROS_DISTRO:-jazzy}"
TL_KIN="${REPO_ROOT}/tl_kinematics"
ROBOTIC_ARM_DRIVER="${REPO_ROOT}/robotic_arm_driver"
DRIVER_NEW_WINDOW="${DRIVER_NEW_WINDOW:-1}"   # 1: 新窗口启动并与本脚本解耦；0: 作为后台 job 启动（会随本脚本退出被清理）
TCB710_SDK_LD_DIR="${TCB710_SDK_LD_DIR:-/home/ubuntu/miniconda3/envs/tcb705/lib}"
SPACEMOUSE_DELTA_SCALE="${SPACEMOUSE_DELTA_SCALE:-1.0}"
SPACEMOUSE_DELTA_RPY_SCALE="${SPACEMOUSE_DELTA_RPY_SCALE:-0.001}"
SPACEMOUSE_ROT_DEADZONE="${SPACEMOUSE_ROT_DEADZONE:-0.08}"
SPACEMOUSE_ROT_SUPPRESS_DOMINANCE_RATIO="${SPACEMOUSE_ROT_SUPPRESS_DOMINANCE_RATIO:-1.5}"
SPACEMOUSE_ROT_SUPPRESS_KEEP_RATIO="${SPACEMOUSE_ROT_SUPPRESS_KEEP_RATIO:-0.0}"

_cleanup_jobs() {
  local p
  for p in $(jobs -p 2>/dev/null || true); do
    if kill -0 "$p" 2>/dev/null; then
      kill "$p" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
}
trap _cleanup_jobs INT TERM EXIT

_ros_setup="/opt/ros/${ROS_DISTRO}/setup.bash"
if [[ ! -f "${_ros_setup}" ]]; then
  echo "错误: 未找到 ${_ros_setup}，请安装对应 ROS 2 或设置 SPACEMOUSE_ROS_DISTRO。" >&2
  exit 1
fi

_install_setup="${REPO_ROOT}/.install/setup.bash"
if [[ ! -f "${_install_setup}" ]]; then
  echo "错误: 未找到 ${_install_setup}，请先在仓库根目录 colcon build（见 README）。" >&2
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
  echo "错误: 未找到 conda.sh。请安装 Conda/Miniforge 或 export CONDA_SH=/绝对路径/conda.sh" >&2
  exit 1
fi

if [[ ! -d "${TL_KIN}/tl_kinematics" ]]; then
  echo "错误: 未找到 ${TL_KIN}/tl_kinematics（运动学脚本目录）。" >&2
  exit 1
fi

if [[ ! -f "${ROBOTIC_ARM_DRIVER}/driver_chuangze_41.py" ]]; then
  echo "错误: 未找到机械臂驱动 ${ROBOTIC_ARM_DRIVER}/driver_chuangze_41.py。" >&2
  exit 1
fi

_py_env() {
  set +u
  # shellcheck source=/dev/null
  source "${_ros_setup}"
  # shellcheck source=/dev/null
  source "${conda_sh}"
  conda activate tl_lerobot
  export PYTHONPATH="${TL_KIN}:${PYTHONPATH:-}"
}

_export_tcb710_sdk_ld_path() {
  if [[ -d "${TCB710_SDK_LD_DIR}" ]]; then
    export LD_LIBRARY_PATH="${TCB710_SDK_LD_DIR}:${LD_LIBRARY_PATH:-}"
  else
    echo "警告: 未找到 TCB710_SDK_LD_DIR=${TCB710_SDK_LD_DIR}，新 TCB710 SDK 可能无法加载 libpython3.10.so.1.0。" >&2
  fi
}

_driver_env() {
  _py_env
  _export_tcb710_sdk_ld_path
}

_start_driver_detached_window() {
  # 在新终端窗口运行 driver，并 disown，避免被 trap 清理；窗口关闭才会退出 driver。
  local term=""
  if command -v gnome-terminal >/dev/null 2>&1; then
    term="gnome-terminal"
  fi

  if [[ -z "${DISPLAY:-}" || -z "${term}" ]]; then
    return 1
  fi

  # 注意：这里显式 source ROS/conda，避免新窗口环境不一致。
  nohup "${term}" -- bash -lc "\
set -e; \
source \"${_ros_setup}\"; \
source \"${conda_sh}\"; \
conda activate tl_lerobot; \
if [[ -d \"${TCB710_SDK_LD_DIR}\" ]]; then export LD_LIBRARY_PATH=\"${TCB710_SDK_LD_DIR}:\${LD_LIBRARY_PATH:-}\"; fi; \
export PYTHONPATH=\"${TL_KIN}:\${PYTHONPATH:-}\"; \
export TL_KINEMATICS_PKG_ROOT=\"${TL_KIN}\"; \
cd \"${ROBOTIC_ARM_DRIVER}\"; \
python3 driver_chuangze_41.py; \
exec bash" >/dev/null 2>&1 &

  # 关键：从当前 shell 的 job 表移除，避免 trap 里 kill jobs -p 杀掉 gnome-terminal
  disown || true
  return 0
}

# 1) 3D 鼠标驱动：仅用 ROS 环境，避免 conda 覆盖 ros2 使用的 Python
(
  set +u
  # shellcheck source=/dev/null
  source "${_ros_setup}"
  cd "${REPO_ROOT}"
  # shellcheck source=/dev/null
  source "${_install_setup}"
  exec ros2 run spacemouse_ros2 spacemouse_node --ros-args -p backend:=hid
) &

# 2) TCB710 机械臂驱动（/joint_states_single、FK 笛卡尔等；需 robotic_arm_driver/TCB710_SDK 下与 nrc_interface 同目录的 _nrc_host*.so）
if [[ "${DRIVER_NEW_WINDOW}" == "1" ]]; then
  if ! _start_driver_detached_window; then
    echo "提示: 未检测到 GUI 终端（DISPLAY/gnome-terminal），改用后台启动 driver（会随本脚本退出被清理）。" >&2
    (
      _driver_env
      export TL_KINEMATICS_PKG_ROOT="${TL_KIN}"
      cd "${ROBOTIC_ARM_DRIVER}"
      exec python3 driver_chuangze_41.py
    ) &
  fi
else
  (
    _driver_env
    export TL_KINEMATICS_PKG_ROOT="${TL_KIN}"
    cd "${ROBOTIC_ARM_DRIVER}"
    exec python3 driver_chuangze_41.py
  ) &
fi

# 3) Joy → 笛卡尔增量；4) 增量 + 关节状态 → IK（与 tl_kinematics/README 一致）
(
  _py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_spacemouse_raw_to_cartesian_delta.py \
    --scale "${SPACEMOUSE_DELTA_SCALE}" \
    --scale_rpy "${SPACEMOUSE_DELTA_RPY_SCALE}" \
    --rot-deadzone "${SPACEMOUSE_ROT_DEADZONE}" \
    --rot-suppress-dominance-ratio "${SPACEMOUSE_ROT_SUPPRESS_DOMINANCE_RATIO}" \
    --rot-suppress-keep-ratio "${SPACEMOUSE_ROT_SUPPRESS_KEEP_RATIO}"
) &

(
  _py_env
  cd "${TL_KIN}"
  exec python3 tl_kinematics/tl_delta_action_to_joints_ik_spacemouse.py
) &

wait
