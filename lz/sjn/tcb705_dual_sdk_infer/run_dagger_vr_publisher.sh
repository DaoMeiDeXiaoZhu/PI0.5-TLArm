#!/usr/bin/env bash
# Standalone VR-pose -> UDP publisher for RL DAgger takeover (tcb705_dual_sdk_infer.dagger_takeover).
# Only the "XRoboToolkit controllers -> UDP absolute poses" half of the teleop stack
# (spacemouse_ros2/start_tlibot_tcb705_dual_vr_direct_sdk.sh) - it never touches the robot SDK, so it is
# safe to run alongside the RL bridge (which does its own EEF-space merge from these UDP packets).
# Do NOT also run spacemouse_ros2's tl_vr_udp_to_cartesian_delta_dual.py: THAT one opens the robot SDK
# ports directly and will fight the RL bridge for control.
#
#   bash run_dagger_vr_publisher.sh
#
# Needs the XR headset/controllers connected and the XRoboToolkit PC service running first.
set -euo pipefail

TL_KIN="${TL_KIN:-/home/ubuntu/lz/spacemouse_ros2/tl_kinematics}"
XROBOTKIT_ROOT="${XROBOTKIT_ROOT:-/home/ubuntu/lz/xrobotoolkit_ws/XRoboToolkit-Teleop-Sample-Python}"
VR_CONDA_ENV="${VR_CONDA_ENV:-xrobotoolkit310}"
VR_UDP_HOST="${VR_UDP_HOST:-127.0.0.1}"
VR_UDP_PORT="${VR_UDP_PORT:-17051}"          # must match --dagger-vr-port on the RL bridge
VR_PUBLISH_HZ="${VR_PUBLISH_HZ:-100.0}"
VR_ACTIVE_THRESHOLD="${VR_ACTIVE_THRESHOLD:-0.9}"
VR_LEFT_RESET_BUTTON="${VR_LEFT_RESET_BUTTON:-X}"
VR_RIGHT_RESET_BUTTON="${VR_RIGHT_RESET_BUTTON:-A}"

[[ -d "$XROBOTKIT_ROOT" ]] || { echo "Missing XROBOTKIT_ROOT=$XROBOTKIT_ROOT" >&2; exit 1; }

echo "[dagger-vr] publishing to ${VR_UDP_HOST}:${VR_UDP_PORT} @ ${VR_PUBLISH_HZ}Hz (must match the RL bridge's --dagger-vr-port)" >&2

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$VR_CONDA_ENV"
export PYTHONPATH="${XROBOTKIT_ROOT}:${XROBOTKIT_ROOT}/dependencies/XRoboToolkit-PC-Service-Pybind:${PYTHONPATH:-}"

cd "$TL_KIN"
exec python3 tl_kinematics/tl_vr_xr_to_udp_delta_dual.py \
  --xrobotoolkit-root "$XROBOTKIT_ROOT" \
  --udp-host "$VR_UDP_HOST" \
  --udp-port "$VR_UDP_PORT" \
  --publish-hz "$VR_PUBLISH_HZ" \
  --active-threshold "$VR_ACTIVE_THRESHOLD" \
  --left-reset-button "$VR_LEFT_RESET_BUTTON" \
  --right-reset-button "$VR_RIGHT_RESET_BUTTON"
