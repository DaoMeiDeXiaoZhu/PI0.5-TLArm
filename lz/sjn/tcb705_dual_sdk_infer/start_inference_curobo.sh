#!/usr/bin/env bash
set -euo pipefail

# Parallel entry point: preserves start_inference.sh unchanged by default while
# enabling the same per-arm cuRobo self-collision models used by VR capture.
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUROBO_ENABLED=true
export CUROBO_PYTHON="${CUROBO_PYTHON:-/home/ubuntu/miniconda3/envs/curobo_vr/bin/python}"
export CUROBO_ROOT="${CUROBO_ROOT:-/home/ubuntu/lz/curobo}"

exec "${BASE_DIR}/start_inference.sh" "$@"
