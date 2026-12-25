#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${CONFIG:-${BASE_DIR}/config/default.json}"
SDK_PYTHON="${SDK_PYTHON:-/home/ubuntu/miniconda3/envs/xrobotoolkit310/bin/python}"
HOME_HZ="${HOME_HZ:-100}"
DURATION_SEC="${DURATION_SEC:-10}"
MAX_STEP_DEG="${MAX_STEP_DEG:-1}"
EXECUTE="${EXECUTE:-false}"
POWER_OFF_AFTER="${POWER_OFF_AFTER:-false}"
OPEN_GRIPPERS="${OPEN_GRIPPERS:-true}"
GRIPPER_OPEN_MIN_RAW="${GRIPPER_OPEN_MIN_RAW:-900}"
GRIPPER_OPEN_ATTEMPTS="${GRIPPER_OPEN_ATTEMPTS:-3}"
GRIPPER_OPEN_WAIT_SEC="${GRIPPER_OPEN_WAIT_SEC:-1.0}"

[[ -x "$SDK_PYTHON" ]] || { echo "SDK Python not executable: $SDK_PYTHON" >&2; exit 2; }
[[ -f "$CONFIG" ]] || { echo "Config not found: $CONFIG" >&2; exit 2; }
SDK_LIB="$(cd "$(dirname "$SDK_PYTHON")/../lib" && pwd)"
[[ -f "$SDK_LIB/libpython3.10.so.1.0" ]] || { echo "Missing libpython3.10.so.1.0 in $SDK_LIB" >&2; exit 2; }

export PYTHONPATH="${BASE_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${SDK_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
ARGS=(
  "${BASE_DIR}/src/tcb705_dual_sdk_infer/go_home_dual.py"
  --config "$CONFIG"
  --hz "$HOME_HZ"
  --duration-sec "$DURATION_SEC"
  --max-step-deg "$MAX_STEP_DEG"
  --gripper-open-min-raw "$GRIPPER_OPEN_MIN_RAW"
  --gripper-open-attempts "$GRIPPER_OPEN_ATTEMPTS"
  --gripper-open-wait-sec "$GRIPPER_OPEN_WAIT_SEC"
)
if [[ "$EXECUTE" == "true" || "$EXECUTE" == "1" ]]; then ARGS+=(--execute); fi
if [[ "$POWER_OFF_AFTER" == "true" || "$POWER_OFF_AFTER" == "1" ]]; then ARGS+=(--power-off-after); fi
if [[ "$OPEN_GRIPPERS" == "true" || "$OPEN_GRIPPERS" == "1" ]]; then ARGS+=(--open-grippers); fi
ARGS+=("$@")

exec "$SDK_PYTHON" "${ARGS[@]}"
