#!/usr/bin/env bash
# Isolated HDF5 joint/EEF replay through CuRobo + low-pass + cubic LocalMotion.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-${BASE_DIR}/config/default.json}"
BRIDGE_PYTHON="${BRIDGE_PYTHON:-/usr/bin/python3}"
SDK_PYTHON="${SDK_PYTHON:-/home/ubuntu/miniconda3/envs/xrobotoolkit310/bin/python}"
REPLAY_SCRIPT="${REPLAY_SCRIPT:-/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/umi/replay_hdf5_target_opening_direct_sdk.sh}"
CONTROL_HZ="${CONTROL_HZ:-100}"
STATE_PUBLISH_HZ="${STATE_PUBLISH_HZ:-30}"
MAX_JOINT_STEP_DEG="${MAX_JOINT_STEP_DEG:-1.0}"
MAX_EEF_POS_STEP_M="${MAX_EEF_POS_STEP_M:-0.05}"
MAX_EEF_ROT_STEP_RAD="${MAX_EEF_ROT_STEP_RAD:-0.5}"
LOCAL_MOTION_LOWPASS_ALPHA="${LOCAL_MOTION_LOWPASS_ALPHA:-0.90}"
LOCAL_MOTION_SPLINE_HORIZON_SAMPLES="${LOCAL_MOTION_SPLINE_HORIZON_SAMPLES:-1.5}"
INPUT_STALE_TIMEOUT_SEC="${INPUT_STALE_TIMEOUT_SEC:-0.25}"
OFFLINE_GATE_PASSED="${OFFLINE_GATE_PASSED:-false}"
VALIDATE_ONLY="${VALIDATE_ONLY:-false}"
ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/tcb705-local-motion-ros-log}"
export ROS_LOG_DIR
mkdir -p "$ROS_LOG_DIR"

[[ -f "$CONFIG" ]] || { echo "Missing config: $CONFIG" >&2; exit 2; }
[[ -x "$BRIDGE_PYTHON" ]] || { echo "Missing bridge Python: $BRIDGE_PYTHON" >&2; exit 2; }
[[ -x "$SDK_PYTHON" ]] || { echo "Missing SDK Python: $SDK_PYTHON" >&2; exit 2; }
[[ -x "$REPLAY_SCRIPT" ]] || { echo "Missing replay script: $REPLAY_SCRIPT" >&2; exit 2; }

execute=false
mode=joint
replay_side=both
previous=""
for argument in "$@"; do
  if [[ "$argument" == "--execute" ]]; then execute=true; fi
  if [[ "$previous" == "--mode" ]]; then mode="$argument"; fi
  if [[ "$previous" == "--side" ]]; then replay_side="$argument"; fi
  if [[ "$previous" == "--max-eef-pos-step-m" ]]; then MAX_EEF_POS_STEP_M="$argument"; fi
  if [[ "$previous" == "--max-eef-rot-step-rad" ]]; then MAX_EEF_ROT_STEP_RAD="$argument"; fi
  if [[ "$argument" == --mode=* ]]; then mode="${argument#--mode=}"; fi
  if [[ "$argument" == --side=* ]]; then replay_side="${argument#--side=}"; fi
  if [[ "$argument" == --max-eef-pos-step-m=* ]]; then MAX_EEF_POS_STEP_M="${argument#--max-eef-pos-step-m=}"; fi
  if [[ "$argument" == --max-eef-rot-step-rad=* ]]; then MAX_EEF_ROT_STEP_RAD="${argument#--max-eef-rot-step-rad=}"; fi
  previous="$argument"
done
if [[ "$mode" != "joint" && "$mode" != "eef" ]]; then
  echo "LocalMotion replay accepts --mode joint or --mode eef; got: $mode" >&2
  exit 2
fi

export PYTHONPATH="${BASE_DIR}/.python_bridge:${BASE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
bridge_args=(
  "${BASE_DIR}/src/tcb705_dual_sdk_infer/ros_local_motion_bridge.py"
  --config "$CONFIG"
  --input-mode "$mode"
  --replay-side "$replay_side"
  --sdk-python "$SDK_PYTHON"
  --control-hz "$CONTROL_HZ"
  --state-publish-hz "$STATE_PUBLISH_HZ"
  --max-joint-step-deg "$MAX_JOINT_STEP_DEG"
  --max-eef-position-step-m "$MAX_EEF_POS_STEP_M"
  --max-eef-rotation-step-rad "$MAX_EEF_ROT_STEP_RAD"
  --lowpass-alpha "$LOCAL_MOTION_LOWPASS_ALPHA"
  --spline-horizon-samples "$LOCAL_MOTION_SPLINE_HORIZON_SAMPLES"
  --input-stale-timeout-sec "$INPUT_STALE_TIMEOUT_SEC"
  --publish-legacy-actual-state
)

if [[ "$VALIDATE_ONLY" == "true" || "$VALIDATE_ONLY" == "1" ]]; then
  "$BRIDGE_PYTHON" "${bridge_args[@]}" --validate-only
  bash -n "$REPLAY_SCRIPT"
  echo "VALID: replay_hdf5_local_motion.sh (mode=${mode})"
  exit 0
fi

# Video-only replay must not initialize or connect either robot arm.
if [[ "$execute" != "true" ]]; then
  echo "Video/dry replay only: LocalMotion bridge will not connect to the robot."
  exec "$REPLAY_SCRIPT" "$@"
fi
if [[ "$OFFLINE_GATE_PASSED" != "true" && "$OFFLINE_GATE_PASSED" != "1" ]]; then
  echo "Live replay blocked: set OFFLINE_GATE_PASSED=true after offline validation." >&2
  exit 2
fi

writer_pattern='eef_direct_bridge.py|direct_bridge.py|sdk_worker.py|arm_local_motion_sdk_worker.py|tl_vr_direct_sdk_teleop_dual.py|tl_reference_nrc_servoj_worker.py|tl_vr_curobo_direct_sdk_teleop_dual.py|go_home_dual.py|ros_local_motion_bridge.py|tl_driver'
if active_writers="$(pgrep -af "$writer_pattern" || true)" && [[ -n "$active_writers" ]]; then
  echo "Another arm SDK writer is already running; replay is blocked:" >&2
  echo "$active_writers" >&2
  exit 2
fi

set +u
source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
set -u
ready_file="$(mktemp /tmp/tcb705-replay-local-motion-ready.XXXXXX)"
rm -f "$ready_file"
bridge_pid=""
cleanup() {
  if [[ -n "$bridge_pid" ]]; then
    kill "$bridge_pid" 2>/dev/null || true
    wait "$bridge_pid" 2>/dev/null || true
  fi
  rm -f "$ready_file"
}
trap cleanup EXIT INT TERM

echo "Starting arms-only LocalMotion executor: mode=${mode}, ${CONTROL_HZ}Hz, alpha=${LOCAL_MOTION_LOWPASS_ALPHA}, spline=${LOCAL_MOTION_SPLINE_HORIZON_SAMPLES}"
"$BRIDGE_PYTHON" "${bridge_args[@]}" --execute --ready-file "$ready_file" &
bridge_pid=$!
for _ in $(seq 1 60); do
  [[ -f "$ready_file" ]] && break
  kill -0 "$bridge_pid" 2>/dev/null || { echo "LocalMotion bridge exited." >&2; exit 2; }
  sleep 1
done
[[ -f "$ready_file" ]] || { echo "Timed out waiting for LocalMotion bridge." >&2; exit 2; }

"$REPLAY_SCRIPT" "$@"
