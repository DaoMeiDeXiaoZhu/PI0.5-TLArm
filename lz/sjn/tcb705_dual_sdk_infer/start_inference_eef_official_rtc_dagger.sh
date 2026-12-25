#!/usr/bin/env bash
# Isolated official-RTC launcher with per-arm VR DAgger takeover.
#
# One eef_direct_bridge/sdk_worker remains the only arm command writer.  VR is
# merged before CuRobo and therefore cannot bypass joint limits, collision
# checks, the 100 Hz resampler, or LocalMotion.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OFFICIAL_LAUNCHER="${BASE_DIR}/start_inference_eef_official_rtc.sh"
XR_SCRIPT="${XR_SCRIPT:-/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/tl_kinematics/tl_vr_xr_to_udp_delta_dual.py}"
XR_PYTHON="${XR_PYTHON:-/home/ubuntu/miniconda3/envs/xrobotoolkit310/bin/python}"
XROBOTKIT_ROOT="${XROBOTKIT_ROOT:-/home/ubuntu/lz/xrobotoolkit_ws/XRoboToolkit-Teleop-Sample-Python}"
VR_UDP_HOST="${DAGGER_VR_HOST:-127.0.0.1}"
VR_UDP_PORT="${DAGGER_VR_PORT:-17051}"
VR_PUBLISH_HZ="${VR_PUBLISH_HZ:-100.0}"
VR_ACTIVE_THRESHOLD="${VR_ACTIVE_THRESHOLD:-0.9}"
VR_LEFT_RESET_BUTTON="${VR_LEFT_RESET_BUTTON:-X}"
VR_RIGHT_RESET_BUTTON="${VR_RIGHT_RESET_BUTTON:-A}"
VALIDATE_ONLY="${VALIDATE_ONLY:-false}"
# The established TL_record_dagger pipeline records ROS topics.  Make the
# DAgger launcher use those exact image topics by default; direct pyrealsense2
# remains an explicit rollback only.
export CAMERA_BACKEND="${CAMERA_BACKEND:-ros_topic}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-3}"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
ROS_CAMERA_SETUP="${ROS_CAMERA_SETUP:-/home/ubuntu/lz/TCB705_VR_DIRECT_SDK_BUNDLE_20260724_dagger/sjn/tcb705_dual_sdk_infer/.ros_jazzy_realsense_overlay/install/setup.bash}"
# DAgger-only rollout defaults. Callers may still override either value.
export STEPS="${STEPS:-20000}"
export SHOW_CAMERAS="${SHOW_CAMERAS:-true}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: DRY_RUN=true|false OFFLINE_GATE_PASSED=true ./start_inference_eef_official_rtc_dagger.sh"
  echo "Hold either VR grip to take over that arm; release returns it to RTC after 0.25 s."
  echo "Defaults: STEPS=20000, SHOW_CAMERAS=true (three-camera preview enabled)."
  echo "Default camera backend: ros_topic; set CAMERA_BACKEND=direct_realsense only for rollback."
  echo "Run the old umi/TL_record_dagger.sh in terminal 2 to open the recording gate and save HDF5."
  echo "Use VALIDATE_ONLY=true for an offline launch-chain check."
  exit 0
fi

for path in "$OFFICIAL_LAUNCHER" "$XR_SCRIPT" "$XR_PYTHON" "$XROBOTKIT_ROOT"; do
  [[ -e "$path" ]] || { echo "Missing DAgger prerequisite: $path" >&2; exit 2; }
done
[[ -x "$XR_PYTHON" ]] || { echo "XR Python is not executable: $XR_PYTHON" >&2; exit 2; }

export PYTHONPATH="${BASE_DIR}/.python_bridge:${BASE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ "$CAMERA_BACKEND" == "ros_topic" ]]; then
  [[ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]] || {
    echo "Missing ROS setup: /opt/ros/${ROS_DISTRO}/setup.bash" >&2
    exit 2
  }
  [[ -f "$ROS_CAMERA_SETUP" ]] || {
    echo "Missing RealSense ROS overlay setup: $ROS_CAMERA_SETUP" >&2
    exit 2
  }
  set +u
  source "/opt/ros/${ROS_DISTRO}/setup.bash"
  source "$ROS_CAMERA_SETUP"
  set -u
fi

if [[ "$VALIDATE_ONLY" == "true" || "$VALIDATE_ONLY" == "1" ]]; then
  bash -n "$OFFICIAL_LAUNCHER"
  bash -n "${BASE_DIR}/start_inference.sh"
  /usr/bin/python3 - <<'PY'
from tcb705_dual_sdk_infer.dagger_takeover import DaggerTakeoverConfig
DaggerTakeoverConfig().validate()
print("VALID: RTC DAgger takeover module and launch chain")
PY
  if [[ "$CAMERA_BACKEND" == "ros_topic" ]]; then
    /usr/bin/python3 - <<'PY'
from tcb705_dual_sdk_infer.ros_camera import RecordingGate
assert not RecordingGate(True, 1.0, True).active()
print("VALID: ROS-topic camera adapter and fail-closed recording gate")
PY
  fi
  echo "VALID: DAgger defaults STEPS=${STEPS} SHOW_CAMERAS=${SHOW_CAMERAS} CAMERA_BACKEND=${CAMERA_BACKEND} ROS_DOMAIN_ID=${ROS_DOMAIN_ID}"
  exit 0
fi

# Fail before opening XR/SDK if another process could command either arm or
# occupy the RTC policy endpoint.  This launcher itself does not match these
# Python process patterns.
writer_pattern='eef_direct_bridge.py|direct_bridge.py|sdk_worker.py|hybrid_bridge.py|arm_local_motion_sdk_worker.py|ros_local_motion_bridge.py|tl_vr_direct_sdk_teleop_dual.py|tl_reference_nrc_servoj_worker.py|tl_vr_curobo_direct_sdk_teleop_dual.py|go_home_dual.py|rtc_policy_server.py|policy_server.py|tl_driver'
if active_writers="$(pgrep -af "$writer_pattern" || true)" && [[ -n "$active_writers" ]]; then
  echo "Another inference/VR/SDK writer is already running; RTC DAgger startup is blocked:" >&2
  echo "$active_writers" >&2
  exit 2
fi

if [[ -x /opt/apps/roboticsservice/runService.sh ]]; then
  /opt/apps/roboticsservice/runService.sh
fi

xr_pid=""
cleanup() {
  if [[ -n "$xr_pid" ]]; then
    kill "$xr_pid" 2>/dev/null || true
    wait "$xr_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

(
  export PYTHONPATH="${XROBOTKIT_ROOT}:${XROBOTKIT_ROOT}/dependencies/XRoboToolkit-PC-Service-Pybind:${PYTHONPATH:-}"
  exec "$XR_PYTHON" "$XR_SCRIPT" \
    --xrobotoolkit-root "$XROBOTKIT_ROOT" \
    --udp-host "$VR_UDP_HOST" \
    --udp-port "$VR_UDP_PORT" \
    --publish-hz "$VR_PUBLISH_HZ" \
    --active-threshold "$VR_ACTIVE_THRESHOLD" \
    --left-reset-button "$VR_LEFT_RESET_BUTTON" \
    --right-reset-button "$VR_RIGHT_RESET_BUTTON"
) &
xr_pid=$!
sleep 1
if ! kill -0 "$xr_pid" 2>/dev/null; then
  echo "XR reader exited during startup; check headset/XRoboToolkit." >&2
  exit 2
fi

export DAGGER_VR=true
export DAGGER_VR_HOST="$VR_UDP_HOST"
export DAGGER_VR_PORT="$VR_UDP_PORT"
export DAGGER_VR_STALE_SEC="${DAGGER_VR_STALE_SEC:-0.5}"
export DAGGER_RELEASE_GRACE_SEC="${DAGGER_RELEASE_GRACE_SEC:-0.25}"
export DAGGER_TRANSLATION_SCALE="${DAGGER_TRANSLATION_SCALE:-0.95}"
export DAGGER_ROTATION_SCALE="${DAGGER_ROTATION_SCALE:-0.48}"
export DAGGER_POSE_LOWPASS_ALPHA="${DAGGER_POSE_LOWPASS_ALPHA:-0.75}"
export DAGGER_GRIPPER_CLOSE_THRESHOLD="${DAGGER_GRIPPER_CLOSE_THRESHOLD:-0.5}"

echo "RTC DAgger ready: steps=${STEPS}, camera_backend=${CAMERA_BACKEND}, camera_preview=${SHOW_CAMERAS}; left/right grip independently takes control; release grace=${DAGGER_RELEASE_GRACE_SEC}s."
echo "Single writer path: merged EEF -> CuRobo -> joint limits -> 100 Hz resampler -> LocalMotion -> SDK."
"$OFFICIAL_LAUNCHER" "$@"
