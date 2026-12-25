#!/usr/bin/env bash
set -euo pipefail

# Start only the existing TCB710 ROS driver. The full SpaceMouse stack must not
# run during policy rollout because it publishes competing joint targets.

EXTERNAL_ROOT="/home/ubuntu/tl_xh/spacemouse_ros2"
ROS_DISTRO="${SPACEMOUSE_ROS_DISTRO:-jazzy}"
ROS_SETUP="/opt/ros/${ROS_DISTRO}/setup.bash"
CONDA_SH="${CONDA_SH:-/home/ubuntu/miniconda3/etc/profile.d/conda.sh}"
TL_KIN="$EXTERNAL_ROOT/tl_kinematics"
DRIVER_DIR="$EXTERNAL_ROOT/robotic_arm_driver"
DRIVER="$DRIVER_DIR/driver_chuangze_41.py"
SDK_LD_DIR="${TCB710_SDK_LD_DIR:-/home/ubuntu/miniconda3/envs/tcb705/lib}"

for required in "$ROS_SETUP" "$CONDA_SH" "$DRIVER"; do
  if [[ ! -f "$required" ]]; then
    echo "Required file not found: $required" >&2
    exit 1
  fi
done

set +u
source "$ROS_SETUP"
source "$CONDA_SH"
conda activate tl_lerobot
set -u

export LD_LIBRARY_PATH="$SDK_LD_DIR:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$TL_KIN:${PYTHONPATH:-}"
export TL_KINEMATICS_PKG_ROOT="$TL_KIN"

echo "Starting TCB710 driver only."
echo "Do not run start_spacemouse_teleop_stack.sh at the same time."
cd "$DRIVER_DIR"
exec python3 "$DRIVER"
