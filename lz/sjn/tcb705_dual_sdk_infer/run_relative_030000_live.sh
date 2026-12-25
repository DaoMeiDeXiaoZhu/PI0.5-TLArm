#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_DIR"

export DRY_RUN=false
export OFFLINE_GATE_PASSED=true
export STEPS="${STEPS:-200}"

exec ./start_inference_eef_relative_no_rtc.sh "$@"
